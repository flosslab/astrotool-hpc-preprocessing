# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import json
import jsonschema
import sys
import warnings
import vtk
import numpy
import re
import zlib
import tracemalloc
import psutil
import vtkmodules.util.pickle_support   # Do not remove: creates marshalling for VTK objects, for pickle (needed for gathering)
import vtkmodules.util.numpy_support as numpy_support
import mpifits_config
import mpifits_errcodes
from vtkmodules.util.vtkImageImportFromArray import vtkImageImportFromArray
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
from pathlib import Path
from mpi4py import MPI
from astropy.io import fits
from datetime import datetime
from astropy.io.fits.verify import VerifyWarning
from time import sleep

# Suppress excessive warnings from astropy ("BLANK" keyword etc.)
warnings.simplefilter('ignore', category=VerifyWarning)

# Splits FITS datacubes (3 axes only at the moment) along the longest axis (X or Y) and renders in parallel
# Saves source header as JSON
# Misses a main: it is intented to be called by jcli_mpi_FITS_render.py

# Based upon previous work by Matteo Farci
# First version 20241202-1
# Last mod FC 20251209-1
# Comments updated FC 20251209-1

# TODO: Get data range from header if available (array_stats_chunked)
# TODO: Move .vtp creation to a separate function (should improve memory handling)
# TODO: Check 2D vs 3D WCS mapping
# TODO: Reproject to WCS (needs astropy.wcs) instead of simple (approximated) transform for VTI/VTP
# TODO: Adopt standard logging module for logging
# TODO: Normalize stats JSON output (improve MomentMap class)
# TODO: Not sure about Y orientation, in theory we should reverse it
# TODO: Uniform string formatting
# TODO: Issues with NAN values when computing isocontours (VTK bug handling NANs from string, which we use as IPC payload)
#       unfortunately, binary strings (GetBinaryOutputString instead of GetOutputString) are not recognized by reader
#       This may become an issue in case we need transmitting VTK objects to a client through a socket


# Constants and configuration parameters: see mpifits_config.py
# Error codes: see mpifits_errcodes.py

# Software version
MPI_FITS_RENDER_VERSION = "20251209-1"

# Globals. Each MPI process has its own copy of globals (with, in general, different values from the others)
g_comm = MPI.COMM_WORLD     # NOTE: actual MPI initialization is done by mpi4py at *import* time
#g_comm = pkl5.Intracomm(MPI.COMM_WORLD) # Suggested for MPI gather issues with large VTK objects. DOES NOT SOLVE and it's way slower
g_rank = g_comm.Get_rank()
g_size = g_comm.Get_size()
g_nodes = 1
g_RAM = round(psutil.virtual_memory().available / (1024 * 1024))  # Total available RAM in MB (per node)
g_array_block_size = mpifits_config.ARRAY_DEFAULT_BLOCK_SIZE
g_z_chunk_size = mpifits_config.ARRAY_DEFAULT_Z_CHUNK_SIZE
g_cube_xsize = 0
g_cube_ysize = 0
g_cube_zsize = 0
g_splitcols = 1
g_splitrows = 1
g_datacube_min = 0
g_datacube_max = 0
g_datacube_mean = 0
g_logfilename = ""
g_jobid_string = ""
g_outputbasefolder = ""
g_start_time = None
g_stats = []


class MomentMap:
    name = ""
    min = ""
    max = ""
    mean = ""
    rms = ""
    std_dev = ""

    def __init__(self, **kwargs):
        self.name = kwargs.get("name", "")
        self.min = float(kwargs.get("min", 0.0))
        self.max = float(kwargs.get("max", 0.0))
        self.mean = float(kwargs.get("mean", 0.0))
        self.rms = float(kwargs.get("rms", 0.0))
        self.std_dev = float(kwargs.get("std_dev", 0.0))
        
    def to_json(self):
        return json.dumps(self.__dict__)


def get_nodes_count():
    global g_comm
    hostname = os.uname()[1]
    all_hostnames = g_comm.allgather(hostname)
    # Deduplicate -> count unique nodes
    unique_nodes = sorted(set(all_hostnames))
    return len(unique_nodes)

# Tunes g_array_block_size and g_z_chunk_size
# To be called after getting datacube size, available RAM, number of nodes
def tune_memory_settings():
    # Note: each process works on its own sub-array
    global g_RAM, g_array_block_size, g_z_chunk_size, g_cube_xsize, g_cube_ysize, g_cube_zsize, g_nodes, g_size
    
    totalRAM_bytes = g_RAM * g_nodes * 1024 * 1024
    g_array_block_size = int(totalRAM_bytes / (g_size * 16 * 8)) # Experimental factor of 16 (x 8 bytes = float64)
    if (g_array_block_size < 1):
        g_array_block_size = 1
    g_z_chunk_size = int(totalRAM_bytes / (g_size * 2 * 8 * g_cube_xsize * g_cube_ysize))
    if (g_z_chunk_size < 1):
        g_z_chunk_size = 1


def profile_start():
    global g_start_time
    tracemalloc.start()
    if (g_rank == 0):
        g_start_time = datetime.now()


def profile_stop(_message):
    global g_start_time

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_peak = g_comm.reduce(peak, op=MPI.SUM)

    if (g_rank == 0):
        end_time = datetime.now()
        elapsed_time = end_time - g_start_time
        elapsed_time = elapsed_time.total_seconds()
        message = _message + f" | Time elapsed: {elapsed_time}s | Peak memory usage: {total_peak / 1024 / 1024:.1f} MB"
        update_progress_log(message)


def validate_input_json(_input_JSON_filename):
    # Validate input JSON file
    global g_rank
    # Validate only if JSON input schema is present
    schema = Path(mpifits_config.INPUT_JSON_SCHEMA)
    if schema.is_file():
        try:
            jsonschema.validate(json.load(open(_input_JSON_filename)), json.load(open(mpifits_config.INPUT_JSON_SCHEMA)))
        except jsonschema.exceptions.ValidationError as e:
            message = "Error: Invalid input JSON (schema validation error)" + format(e)
            if (g_rank == 0):
                print(message) # We do not have jobid at this point, so we cannot log
            # This is a critical error
            save_closing_json(False, mpifits_errcodes.ERRCODE_INPUT_JSON_ERROR, message)
            MPI.Finalize()
            sys.exit(1)
    else:
        message = "Warning: Input JSON schema not found, skipping validation"
        # We do not have jobid at this point, so we cannot log
        if (mpifits_config.VERBOSE_LEVEL > 0):
            if (g_rank == 0):
                print(message)


def remove_leading_slash(s):
    if s.startswith('/'):
        s = s[1:]
    return s


# Used by set_splitting()
def most_similar_factors(n):
    sqrt_n = int(numpy.floor(numpy.sqrt(n)))
    for i in range(sqrt_n, 0, -1):
        if n % i == 0:
            j = n // i
            return (i, j) if i <= j else (j, i)

# Finds optimal XY splitting vs number of processes and datacube shape
# Updates global variables g_splitcols, g_splitrows
def set_splitting(cube_w, cube_h):
    global g_splitcols, g_splitrows, g_size
    # Set XY splitting based on number of processes
    if (g_size == 1):
        # No splitting
        g_splitcols = 1
        g_splitrows = 1
    else:
        g_splitcols, g_splitrows = most_similar_factors(g_size)
        if (cube_w > cube_h) and (g_splitrows > g_splitcols):
            # Swap rows and columns
            g_splitcols, g_splitrows = g_splitrows, g_splitcols


def clean_jobid(_jobid_string):
    return re.sub(r'\W', '', _jobid_string) # Remove non-alphanumeric characters (underscore is considered alphanumeric)


def create_output_filename(_optstring, _output_filetype):
    global g_jobid_string
    
    if (g_jobid_string == None):
        g_jobid_string = ''
    output_filetype = _output_filetype.upper()
    clean_jobid_string = ''

    if (mpifits_config.USE_JOBID_IN_FILENAME == False) and (_optstring == ''):
        # If we do not use jobid in filename and no optstring is provided, we use a default name
        clean_jobid_string = mpifits_config.OUTPUT_DEFAULT_FILENAME    
    # Filename is [<jobid>][_<optstring>].<output_filetype>
    if (mpifits_config.USE_JOBID_IN_FILENAME == True) or (output_filetype == 'LOG'):   # Log has jobid in filename even if USE_JOBID_IN_FILENAME is False
        if (g_jobid_string == ''):
            # If jobid is not available, we use a default name
            clean_jobid_string = mpifits_config.OUTPUT_DEFAULT_FILENAME
        else:
            clean_jobid_string = g_jobid_string
    if (_optstring != '' and clean_jobid_string != ''):
        out_name = clean_jobid_string + '_' + _optstring
    else:
        if (clean_jobid_string != ''):
            out_name = clean_jobid_string
        else:
            out_name = _optstring
    if (output_filetype == 'LOG'):
        return out_name + ('.log')
    if (output_filetype == 'JSON'):
        return out_name + ('.json')
    if (output_filetype == 'VTI'):
        return out_name + ('.vti')
    if (output_filetype == 'VTP'):
        return out_name + ('.vtp')
    if (output_filetype == 'PNG'):
        return out_name + ('.png')
    return 'FILENAME_ERROR'


# Returns folder name
# Usually our output file structure is:
# <FileID = hash(FITSfile)>/
#   <jobid>/ (if SAVE_IN_JOBID_SUBFOLDER is True)
#     <subfolder>/ (if _subfolder is not empty) 
#       <filename>.<filetype>
# where subfolder is one of:
# MOMENTMAPS_SUBFOLDER, ISOCONTOURS_SUBFOLDER, LOGS_SUBFOLDER, CUBE_SUBFOLDER, SLICES_SUBFOLDER
def create_output_folder(_subfolder):
    global g_outputbasefolder, g_jobid_string

    if (mpifits_config.SAVE_IN_JOBID_SUBFOLDER == True):
        folder = os.path.join(g_outputbasefolder, g_jobid_string)
    else:
        folder = g_outputbasefolder
    if (_subfolder != ''):
            folder = os.path.join(folder, _subfolder)
    if not os.path.exists(folder):
        try:
            os.makedirs(folder)
            sleep(mpifits_config.WAIT_AFTER_FOLDER_CREATION_SECONDS)
        except OSError as e:
            message = "Error: Cannot create output folder" + format(e)
            print(message)
            # We pass "" as outputfolder since we failed to create it
            save_closing_json(False, mpifits_errcodes.ERRCODE_FILE_WRITE_ERROR, message)
            MPI.Finalize()  # Inability to write output is a critical error
            sys.exit(1)
    return folder


def create_output_folders():
    for subfolder in [mpifits_config.MOMENTS_SUBFOLDER, 
                      mpifits_config.ISOCONTOURS_SUBFOLDER, 
                      mpifits_config.LOGS_SUBFOLDER, 
                      mpifits_config.CUBE_SUBFOLDER, 
                      mpifits_config.SLICES_SUBFOLDER]:
        # Create output folder for each subfolder
        create_output_folder(subfolder)


def create_progress_log():
    global g_logfilename, g_jobid_string
    # Actually we already created the logs output folder in create_output_folders(); we just need the folder name
    logfolder = create_output_folder(mpifits_config.LOGS_SUBFOLDER)
    output_filename = create_output_filename('', 'LOG')
    g_logfilename = os.path.join(logfolder, output_filename)
    try:
        with open(g_logfilename, 'w') as f:
            now = datetime.now()
            f.write(str(now) + ' - Progress log for job ' + g_jobid_string + '\n')
            f.close()
    except OSError as e:
        message = "Error: Cannot create progress log" + format(e)
        print(message)
        save_closing_json(False, mpifits_errcodes.ERRCODE_FILE_WRITE_ERROR, message)
        MPI.Finalize()
        sys.exit(1)    


def update_progress_log(_message):
    global g_logfilename
    try:
        with open(g_logfilename, 'a') as f:
            now = datetime.now()
            f.write(str(now) + ' - ' + _message + '\n')
            f.close()
    except OSError as e:
        message = "Error: Cannot write to progress log" + format(e)
        print(message)
        save_closing_json(False, mpifits_errcodes.ERRCODE_FILE_WRITE_ERROR, message)
        MPI.Finalize()
        sys.exit(1)


def save_fits_header_as_json(_header):
    # We need the folder name
    output_folder = create_output_folder(mpifits_config.CUBE_SUBFOLDER)
    output_filename = create_output_filename('header', 'JSON')
    output_filename = os.path.join(output_folder, output_filename)

    result = json.dumps({x[0]: {'descr': x[2], 'value': x[1]} for x in _header._cards}, indent=2)
    try:
        with open(output_filename, 'w') as f:
            f.write(result)
            f.close()
    except OSError as e:
        message = "Error: Cannot write header JSON file" + format(e)
        update_progress_log(message)
        print(message)
        save_closing_json(mpifits_errcodes.ERRCODE_FILE_WRITE_ERROR, message)
        MPI.Finalize()
        sys.exit(1)


def save_datacube_stats_json(_min, _max, _mean, _rms, _stddev):
    output_folder = create_output_folder(mpifits_config.CUBE_SUBFOLDER)
    output_filename = create_output_filename('cubestats', 'JSON')
    output_filename = os.path.join(output_folder, output_filename)
    output_dict = {'min': float(_min), 'max': float(_max), 'mean': float(_mean), 'rms': float(_rms), 'std_dev': float(_stddev)}
    result = json.dumps(output_dict, indent=2)
    try:
        with open(output_filename, 'w') as f:
            f.write(result)
            f.close()
    except OSError as e:
        message = "Error: Cannot write datacube stats JSON file" + format(e)
        update_progress_log(message)
        print(message)
        MPI.Finalize()
        sys.exit(1)


def save_momentmap_stats_json(_order, _min, _max, _mean, _rms, _stddev):
    output_folder = create_output_folder(mpifits_config.MOMENTS_SUBFOLDER)
    output_filename = create_output_filename('moment_stats_' + str(_order), 'JSON')
    output_filename = os.path.join(output_folder, output_filename)
    moment_stats = MomentMap(**{
                            "name": 'Moment ' + str(_order),
                            "min": _min,
                            "max": _max,
                            "mean" : _mean,
                            "rms" : _rms,
                            "std_dev" : _stddev
                            })
    result = moment_stats.to_json()
    try:
        with open(output_filename, 'w') as f:
            f.write(result)
            f.close()
    except OSError as e:
        message = "Error: Cannot write moment map stats JSON file" + format(e)
        update_progress_log(message)
        print(message)
        MPI.Finalize()
        sys.exit(1)


def append_plane_stats_json(_zvalue, _min, _max, _mean, _rms, _stddev):
    global g_stats

    g_stats.append({
        "z": _zvalue,
        "data": {
            "min": float(_min),
            "max": float(_max),
            "mean": float(_mean),
            "rms": float(_rms),
            "std_dev": float(_stddev)
        }
    })


def save_planes_stats_json():
    global g_stats
    output_folder = create_output_folder(mpifits_config.SLICES_SUBFOLDER) 
    output_filename = create_output_filename('slice_stats', 'JSON') 
    output_filename = os.path.join(output_folder, output_filename)    
    # Save array back to file
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(g_stats, f, indent=2)


def save_closing_json(_success, _errcode, _message):
    # We save a "closing" JSON file with the same name as the jobid
    # If jobid is not available (example: error parsing input JSON, which carries jobid),
    # we use a default file name
    global g_jobid_string, g_outputbasefolder

    # First of all, we check if output base folder actually exists and is writable
    # Needed, because create_output_folder() would call save_closing_json() on failure
    # and this would throw a recursion error
    if not os.path.exists(g_outputbasefolder):        
        message = "Error: Output base folder does not exist: " + g_outputbasefolder
        print(message)
        output_dict = {}
        output_dict['jobid'] = g_jobid_string
        output_dict['success'] = _success
        output_dict['data'] = {}
        output_dict['data']['errcode'] = _errcode
        output_dict['data']['message'] = _message
        if (g_jobid_string == ''):
            output_filename = mpifits_config.OUTPUT_JSON_DEFAULT_FILENAME
        else:
            output_filename = create_output_filename(g_jobid_string, 'JSON')
        try:
            with open(output_filename, 'w') as f:
                json.dump(output_dict, f, indent=2)
                os.sync()  # Ensure the file is written to disk
                f.close()
                MPI.Finalize()
                sys.exit(1)
        except OSError as e:
            message = "Error: Cannot write closing JSON file" + format(e)
            print(message)
            MPI.Finalize()
            sys.exit(1)
    if not os.access(g_outputbasefolder, os.W_OK):
        message = "Error: Output base folder is not writable: " + g_outputbasefolder
        print(message)
        output_dict = {}
        output_dict['jobid'] = g_jobid_string
        output_dict['success'] = _success
        output_dict['data'] = {}
        output_dict['data']['errcode'] = _errcode
        output_dict['data']['message'] = _message
        if (g_jobid_string == ''):
            output_filename = mpifits_config.OUTPUT_JSON_DEFAULT_FILENAME
        else:
            output_filename = create_output_filename(g_jobid_string, 'JSON')
        try:
            with open(output_filename, 'w') as f:
                json.dump(output_dict, f, indent=2)
                os.sync()  # Ensure the file is written to disk
                f.close()
                MPI.Finalize()
                sys.exit(1)
        except OSError as e:
            message = "Error: Cannot write closing JSON file" + format(e)
            print(message)
            MPI.Finalize()
            sys.exit(1)

    # OK, at least the output base folder exists and is writable

    folder = create_output_folder(mpifits_config.LOGS_SUBFOLDER)
    # Just as progress log, output JSON needs JobID in its name, 
    # so hpc_webserver can find it among various jobs using the same FITS file
    if (g_jobid_string == ''):
        output_filename = mpifits_config.OUTPUT_JSON_DEFAULT_FILENAME
    else:
        output_filename = create_output_filename(g_jobid_string, 'JSON')
    output_filename = os.path.join(folder, output_filename)
    output_dict = {}
    output_dict['jobid'] = g_jobid_string
    output_dict['success'] = _success
    output_dict['data'] = {}
    output_dict['data']['errcode'] = _errcode
    output_dict['data']['message'] = _message
    try:
        with open(output_filename, 'w') as f:
            json.dump(output_dict, f, indent=2)
            os.sync()  # Ensure the file is written to disk
            f.close()
    except OSError as e:
        message = "Error: Cannot write closing JSON file" + format(e)
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
        MPI.Finalize()
        sys.exit(1)


def serialize_polydata(_poly):
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetInputData(_poly)
    try:
        writer.WriteToOutputStringOn()
        writer.Write()
        outstring = writer.GetOutputString()
        return outstring.encode() if isinstance(outstring, str) else bytes(memoryview(outstring))
    except AttributeError:
        # Fatal
        if (g_rank == 0):
            message = "Error: vtkXMLPolyDataWriter.WriteToOutputStringOn() not available"
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        MPI.Finalize()
        sys.exit(1)


def deserialize_polydata(_serialized_poly):
    reader = vtk.vtkXMLPolyDataReader()
    try:
        reader.ReadFromInputStringOn()
        reader.SetInputString(_serialized_poly)
        reader.Update()
        return reader.GetOutput()
    except AttributeError:
        # Fatal
        if (g_rank == 0):
            message = "Error: vtkXMLPolyDataWriter.ReadFromInputStringOn() not available"
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        MPI.Finalize()
        sys.exit(1)


def gather_polydata_safe(_local_poly, _root=0, _compress=True):
    # MPI-safe gather for vtkPolyData (avoids 2 GB limit)
    global g_rank, g_size, g_comm

    if g_rank == 0:
        result = []
        if _local_poly is not None:
            result.append(_local_poly)
        for src in range(g_size):
            if src == 0: 
                continue    # Root already has its own polydata, does not need to recv it
            total_size = g_comm.recv(source=src, tag=10) # Tag value is not important in itself, but must be unique
            n_chunks = g_comm.recv(source=src, tag=11) # We start from 10 to leave room for other tags (not used ATM)
            if total_size == 0 or n_chunks == 0: 
                message = f"gather_polydata_safe: Rank {src} sent empty polydata (total_size=0), skipping" 
                update_progress_log(message) 
                if (mpifits_config.VERBOSE_LEVEL > 0): 
                    print(message, flush=True) 
                continue            
            buf = bytearray(total_size)
            off = 0
            for i in range(n_chunks):
                part = numpy.empty(min(mpifits_config.VTP_CHUNK_SIZE, total_size - off), dtype=numpy.uint8)
                g_comm.Recv([part, MPI.BYTE], source=src, tag=12 + i)
                buf[off:off+len(part)] = part.tobytes()
                off += len(part)
            if _compress:
                data = zlib.decompress(bytes(buf))
            else:
                data = bytes(buf)
            result.append(deserialize_polydata(data))
        return result
    else:
        if _local_poly is None:
            g_comm.send(0, dest=0, tag=10)
            g_comm.send(0, dest=0, tag=11)
            return
        data = serialize_polydata(_local_poly)
        if _compress: 
            data = zlib.compress(data, mpifits_config.VTP_CHUNK_COMPR_LEVEL)
        total_size = len(data)
        n_chunks = (total_size + mpifits_config.VTP_CHUNK_SIZE - 1) // mpifits_config.VTP_CHUNK_SIZE
        g_comm.send(total_size, dest=0, tag=10)
        g_comm.send(n_chunks, dest=0, tag=11)
        off = 0
        for i in range(n_chunks):
            chunk = numpy.frombuffer(data[off:off + mpifits_config.VTP_CHUNK_SIZE], dtype=numpy.uint8)
            g_comm.Send([chunk, MPI.BYTE], dest=0, tag=12 + i)
            off += mpifits_config.VTP_CHUNK_SIZE


# Very fast, but never meets required target reduction and fills the log with Jacobi warnings
def poly_reduction_QC(_poly_data, _targetReduction):
    # 1. Short-circuit: no reduction requested
    if _targetReduction <= 0.0 or _poly_data is None:
        return _poly_data

    n_in = _poly_data.GetNumberOfPolys()
    if n_in == 0:
        return _poly_data

    # --- 5. Compute bounding box ---
    bounds = _poly_data.GetBounds()
    dx = bounds[1] - bounds[0]
    dy = bounds[3] - bounds[2]
    dz = bounds[5] - bounds[4]

    if dx <= 0 or dy <= 0 or dz <= 0:
        return _poly_data  # fallback

    # --- 6. Determine grid resolution for QuadricClustering ---
    # Empirical linear scaling
    scalar = (1.0 - _targetReduction) ** (1.0 / 3.0)
    scalar = max(0.05, scalar)  # avoid extremely coarse grids
    scalar = scalar * 40 # empirical scaling factor to have reasonable results. I do not like it a bit...

    base_div = int(200 * scalar)  # starting reference divisions
    L = dx + dy + dz
    Nx = max(4, int(base_div * (dx / L)))
    Ny = max(4, int(base_div * (dy / L)))
    Nz = max(4, int(base_div * (dz / L)))

    # --- 7. Apply QuadricClustering ---
    qc = vtk.vtkQuadricClustering()
    qc.SetInputData(_poly_data)
    qc.SetNumberOfXDivisions(Nx)
    qc.SetNumberOfYDivisions(Ny)
    qc.SetNumberOfZDivisions(Nz)
    qc.CopyCellDataOn()  
    qc.Update()
    out = qc.GetOutput()

    # --- 8. Fallback in case clustering produces empty output ---
    if out.GetNumberOfPolys() == 0:
        return _poly_data

    return out
    


def poly_reduction(_poly_data, _targetReduction):
    # Decimation of vtkPolyData only works on triangular meshes, unfortunately (another VTK limitation)
    # 1. Triangulate
    triangulator = vtk.vtkTriangleFilter()
    triangulator.SetInputData(_poly_data)
    triangulator.Update()
    tri_poly = triangulator.GetOutput()

    # 2. Decimate
    # Note that we cannot use vtkQuadricDecimation because it often fails with vtkFlyingEdgesFilter-created
    # meshes. It works well with scanned 3D surfaces, but not with isocontours from volumetric data
    decimate = vtk.vtkDecimatePro()
    decimate.SetInputData(tri_poly)
    decimate.SetTargetReduction(_targetReduction)
    # PreserveTopologyOff is needed to reach high decimation levels
    decimate.PreserveTopologyOff()
    decimate.Update()
    return decimate.GetOutput()


def get_value_from_header(_header, _keyword):
    # Returns the value of the keyword from the header
    for x in _header._cards:
        # [0] = keyword, [1] = value, [2] = description
        keyword_found = x[0]
        if (keyword_found == _keyword):
            return x[1]
    return None


def get_transform_values_from_header(_header):
    # Returns a dictionary with the values of transform-related header fields
    global g_rank

    transform_values = {}
    keywords = ['CRPIX1', 'CRPIX2', 'CRPIX3', 'CRVAL1', 'CRVAL2', 'CRVAL3', 'CDELT1', 'CDELT2', 'CDELT3']
    for keyword in keywords:
        value = get_value_from_header(_header, keyword)
        transform_values[keyword] = value
    if transform_values['CRPIX3'] is None:
        transform_values['CRPIX3'] = 1.0
    if transform_values['CRVAL3'] is None:
        transform_values['CRVAL3'] = 0.0
    if transform_values['CDELT3'] is None:
        transform_values['CDELT3'] = 1.0

    return transform_values


def get_data_range_from_header(_header):
    min_found = False
    max_found = False
    min_value = 0
    max_value = 0
    for x in _header._cards:
        # [0] = keyword, [1] = value, [2] = description
        keyword = x[0]
        if (keyword == 'DATAMIN'):
            min_found = True
            min_value = x[1]
        if (keyword == 'DATAMAX'):
            max_found = True
            max_value = x[1]
        if (min_found and max_found):
            break
    return min_found, max_found, min_value, max_value


def get_data_range_from_array(_subarray):
    global g_comm    
    # Each process computes its own min/max
    min_value = numpy.nanmin(_subarray)
    max_value = numpy.nanmax(_subarray)
    # Gather min/max values from all processes
    min_value = g_comm.allreduce(min_value, op=MPI.MIN)
    max_value = g_comm.allreduce(max_value, op=MPI.MAX)
    # allreduce is an all-to-all operation, so now all processes have the same min/max values
    if numpy.isnan(min_value):
        min_value = 0
    if numpy.isnan(max_value):
        max_value = 0
    return min_value, max_value


# We switched to these memory-saving chunked versions (a tiny bit slower)
def array_valids_chunked(_subarray):
    global g_comm, g_array_block_size
    # Each process computes its own number of not-nans
    valid_values = 0
    flat = _subarray.ravel(order="K")
    n = flat.shape[0]
    for i in range(0, n, g_array_block_size):
        block = flat[i: i + g_array_block_size]
        valid_values += numpy.count_nonzero(~numpy.isnan(block))
    valid_value = g_comm.allreduce(valid_values, op=MPI.SUM)
    if numpy.isnan(valid_value):
        valid_value = 0
    return valid_value


def array_sum_chunked(_subarray):
    global g_comm, g_array_block_size
    # Each process computes its own sum
    sum_value = 0.0
    flat = _subarray.ravel(order="K")
    n = flat.shape[0]
    for i in range(0, n, g_array_block_size):
        block = flat[i: i + g_array_block_size]
        sum_value += numpy.nansum(block, dtype=numpy.float64)
    sum_value = g_comm.allreduce(sum_value, op=MPI.SUM)
    return 0.0 if numpy.isnan(sum_value) else sum_value


def array_squared_sum_chunked(_subarray):
    # Sum of squares of non-NaN values in chunks. Uses numpy.nansum(block*block)
    # to avoid building a large boolean mask; only a single chunk-sized temp
    # array is created for the product
    global g_comm, g_array_block_size
    sq_sum_value = 0.0
    flat = _subarray.ravel()
    n = flat.shape[0]

    for i in range(0, n, g_array_block_size):
        block = flat[i:i + g_array_block_size]
        # One chunk-sized temp (block*block); nansum ignores NaNs
        sq_sum_value += numpy.nansum(numpy.square(block, dtype=numpy.float64))

    sq_sum_value = g_comm.allreduce(sq_sum_value, op=MPI.SUM)
    if numpy.isnan(sq_sum_value):
        sq_sum_value = 0.0
    return sq_sum_value


def array_stats_chunked(_subarray):
    valid_values = array_valids_chunked(_subarray)
    if valid_values == 0:
        min_value = 0
        max_value = 0
        mean_value = 0
        rms_value = 0
        stddev_value = 0
    else:
        min_value, max_value = get_data_range_from_array(_subarray)
        sum_value = array_sum_chunked(_subarray)
        squared_sum_value = array_squared_sum_chunked(_subarray)
        mean_value = sum_value / valid_values
        rms_value = numpy.sqrt(squared_sum_value / valid_values)
        stddev_value = numpy.sqrt((squared_sum_value / valid_values) - (mean_value * mean_value))
    return min_value, max_value, mean_value, rms_value, stddev_value


# Convert 2D numpy array to 2D VTK image (using numpy_support)
def array2D_to_vtk_image(_array):
    # Create VTK data array from numpy array (which is what AstroPy returns)
    _array = _array.astype(numpy.float32)
    rows, cols = _array.shape
    flat_array = _array.ravel()
    vtk_data_array = numpy_support.numpy_to_vtk(flat_array, deep=True, array_type=vtk.VTK_FLOAT)
    vtk_data_array.SetName("FITSImage")
    vtk_data_array.SetNumberOfComponents(1)
    # Transform VTK data array into VTK image:
    # Create image container
    image_data = vtk.vtkImageData()
    # Set image size along X,Y
    image_data.SetDimensions(cols, rows, 1)
    # Set number of elements
    vtk_data_array.SetNumberOfTuples(len(flat_array))
    # Set actual data
    image_data.GetPointData().SetScalars(vtk_data_array)
    return image_data


# Convert 3D numpy array to 3D VTK image (using numpy_support)
def array3D_to_vtk_image(_array):
    # Create VTK data array from numpy array (which is what AstroPy returns)
    if _array.dtype != numpy.float32:
        _array = _array.astype(numpy.float32, copy=False)    
    zsize, ysize, xsize = _array.shape
    vtk_data_array = numpy_support.numpy_to_vtk(
        _array.ravel(order="K"), deep=False, array_type=vtk.VTK_FLOAT
    )
    vtk_data_array.SetName("FITSImage")
    vtk_data_array.SetNumberOfComponents(1)
    # Transform VTK data array into VTK image:
    # Create image container
    image_data = vtk.vtkImageData()
    # Set image size along X,Y,Z
    image_data.SetDimensions(xsize, ysize, zsize)
    # Set spacing
    image_data.SetSpacing(1.0, 1.0, 1.0)
    # Set origin
    image_data.SetOrigin(0.0, 0.0, 0.0)
    # Set actual data
    image_data.GetPointData().SetScalars(vtk_data_array)
    return image_data


# Not working and does not reduce memory usage
def array3D_to_vtk_image_zero_copy(_array):
    # 1) Ensure dtype + C-contiguous (copies only if necessary)
    if _array.dtype != numpy.float32 or not _array.flags.c_contiguous:
        _array = numpy.ascontiguousarray(_array, dtype=numpy.float32)

    # 2) Validate shape (Z, Y, X) -> VTK expects X fastest
    if _array.ndim != 3:
        raise ValueError(f"Expected a 3D array, got shape={_array.shape}")
    z, y, x = _array.shape

    # 3) Import without copying the data
    importer = vtk.vtkImageImport()
    importer.CopyImportVoidPointer(_array, _array.nbytes)      # wraps existing buffer; no data copy
    importer.SetDataScalarTypeToFloat()
    importer.SetNumberOfScalarComponents(1)

    # Describe data layout to VTK (x fastest)
    importer.SetWholeExtent(0, x-1, 0, y-1, 0, z-1)
    importer.SetDataExtentToWholeExtent()
    importer.SetDataSpacing(1.0, 1.0, 1.0)
    importer.SetDataOrigin(0.0, 0.0, 0.0)

    importer.Update()
    image_data = importer.GetOutput()

    # 4) Pin references to avoid lifetime issues (critical!)
    image_data._np_array_ref = _array        # keep NumPy buffer alive
    image_data._importer_ref = importer   # keep importer alive

    return image_data


# Convert numpy array to VTK image (using "for" loop)
# (slow! Useful for debugging only)
def array3D_to_vtk_image_loop(_array):
    # Create VTK data array from numpy array (which is what AstroPy returns)
    z, y, x = _array.shape
    flat_array = _array.ravel()
    vtk_data_array = vtk.vtkFloatArray()
    vtk_data_array.SetName("FITSImage")
    vtk_data_array.SetNumberOfComponents(1)
    # Copy data to VTK data array
    tuples = len(flat_array)
    vtk_data_array.SetNumberOfTuples(tuples)
    for i, val in enumerate(flat_array):
        vtk_data_array.SetValue(i, val)
    # Transform VTK data array into VTK image:
    # Create image container
    image_data = vtk.vtkImageData()
    # Set image size along X,Y,Z
    image_data.SetDimensions(x, y, z)
    # Set actual data
    image_data.GetPointData().SetScalars(vtk_data_array)
    return image_data


# Update vtkImageData so ParaView axes show FITS WCS linear coordinates
def transform_vtkimage(_image_data,
                       cdelt1, crpix1, crval1, cdelt2, crpix2, crval2):
    # VTK allows negative spacing: keep CDELT sign
    spacing_x = cdelt1
    spacing_y = cdelt2
    spacing_z = 1.0
    # Compute origin (world coord of voxel index 0)
    origin_x = crval1 - (crpix1 - 1.0) * cdelt1
    origin_y = crval2 - (crpix2 - 1.0) * cdelt2
    origin_z = 0.0
    # Apply to vtkImageData
    _image_data.SetSpacing(spacing_x, spacing_y, spacing_z)
    _image_data.SetOrigin(origin_x, origin_y, origin_z)

    return _image_data


 # Same for vtkPolyData (isocontours)
def transform_vtp(_poly_data, _cdelt1, _crpix1, _crpix2, _crval1, _crval2):
    # Applies a transform to the VTP _poly_data
    # The transform is based on the FITS header values
    pixel_scale = _cdelt1
    translate_x = _crval1 - (_crpix1 - 1.5) * pixel_scale
    translate_y = _crval2 - (_crpix2 - 1.5) * pixel_scale

    transform = vtk.vtkTransform()
    transform.Translate(translate_x, translate_y, 0)
    transform.Scale(pixel_scale, pixel_scale, pixel_scale)
    transformFilter = vtk.vtkTransformPolyDataFilter()
    transformFilter.SetInputData(_poly_data)
    transformFilter.SetTransform(transform)
    transformFilter.Update()
    transformed_polyData = transformFilter.GetOutput()
    return transformed_polyData


# Computes and returns moment maps and their statistics. Gathers to root, but does not save to file
# _order_values is a dictionary (Python associative array) and contains required orders (ie [0,1,2] for 0+1+2)
# A moment map is a 2D image where for each X,Y we compute the moment of the Z axis
# Returns lists of VTK images and stats. If a order was not required, the corresponding element is empty
# Memory-saving version (a bit slower): processes the cube in chunks along Z axis
def moment_maps_with_stats_chunked(_sub_cube, _order_values, _transform_values):
    global g_comm, g_rank
    global g_cube_xsize, g_cube_ysize, g_cube_zsize
    cdelt3 = _transform_values['CDELT3']
    crpix3 = _transform_values['CRPIX3']
    crval3 = _transform_values['CRVAL3']

    valid_orders = {0, 1, 2, 6, 8, 10}
    if not all(x in valid_orders for x in _order_values):
        if g_rank == 0:
            message = "Error: Invalid moment map order " + str(_order_values)
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        return None

    vdelt3 = abs(cdelt3)
    initSlice = crval3 - cdelt3 * (crpix3 - 1)
    sub_zsize, sub_ysize, sub_xsize = _sub_cube.shape

    # Prepare outputs (float32 to save memory, but we use float64 in accumulators)
    sub_mommaps = {}
    for m in _order_values:
        sub_mommaps[m] = numpy.zeros((sub_ysize, sub_xsize), dtype=numpy.float32)

    # Compute velocity array (1D) once
    z = sub_zsize
    vel = (numpy.arange(z, dtype=numpy.float64) * cdelt3 + initSlice)  # shape (z,)

    # ---- MOMENT 0: integral (sum over z) ----
    if 0 in _order_values:
        # accumulate nansum over chunks to avoid creating a full copy
        m0 = numpy.zeros((sub_ysize, sub_xsize), dtype=numpy.float64)  # use float64 accumulator
        for z0 in range(0, z, g_z_chunk_size):
            z1 = min(z, z0 + g_z_chunk_size)
            chunk = numpy.nan_to_num(_sub_cube[z0:z1, :, :], nan=0.0)  # replace NaNs with 0. Shape: (cz, y, x)            
            # nansum over chunk (vectorized in C) -> shape (y,x)
            m0 += numpy.nansum(chunk, axis=0)
            # free chunk reference
            del chunk 
        m0 *= vdelt3
        # store as float32 (downcast to save memory)
        sub_mommaps[0][:,:] = m0.astype(numpy.float32)
        order0_computed = True
    else:
        order0_computed = False

    # ---- MOMENT 1 and 2 ----
    if 1 in _order_values or 2 in _order_values:
        # need moment0; recompute if not computed
        if order0_computed:
            moment0 = sub_mommaps[0].astype(numpy.float64)  # convert to intermediate float64 for calculations
        else:
            # compute moment0 same as above
            moment0 = numpy.zeros((sub_ysize, sub_xsize), dtype=numpy.float64)
            for z0 in range(0, z, g_z_chunk_size):
                z1 = min(z, z0 + g_z_chunk_size)
                chunk = numpy.nan_to_num(_sub_cube[z0:z1, :, :], nan=0.0)
                moment0 += numpy.nansum(chunk, axis=0)
                del chunk
            moment0 *= vdelt3

        # Weighted sum: sum_k cube_k * vel_k
        weighted_sum = numpy.zeros((sub_ysize, sub_xsize), dtype=numpy.float64)
        for z0 in range(0, z, g_z_chunk_size):
            z1 = min(z, z0 + g_z_chunk_size)
            cz = z1 - z0
            chunk = numpy.nan_to_num(_sub_cube[z0:z1, :, :], nan=0.0)
            # vel slice shape (cz,) -> (cz,1,1) numpy broadcast when multiplied with chunk
            vel_block = vel[z0:z1].reshape((cz, 1, 1))
            # Multiply within chunk (memory is chunk-sized) and sum over cz
            # Use nansum to ignore NaNs in cube
            weighted_sum += numpy.nansum(chunk * vel_block, axis=0)
            del chunk, vel_block
        weighted_sum *= vdelt3

        # compute moment1 = weighted_sum / moment0 (NaNs handled safely)
        # where moment0 == 0 set to 0
        with numpy.errstate(invalid='ignore', divide='ignore'):
            moment1 = numpy.divide(weighted_sum, moment0, out=numpy.zeros_like(weighted_sum), where=(moment0 != 0))
        # sanitize NaNs -> 0.0
        moment1_no_nans = numpy.nan_to_num(moment1, nan=0.0, copy=False)

        if 1 in _order_values:
            sub_mommaps[1][:,:] = moment1_no_nans.astype(numpy.float32)

        if 2 in _order_values:
            # Use algebraic expansion to compute numerator:
            # numerator = sum_k cube_k * (vel_k - m1)^2
            # = sum_k cube_k * vel_k^2 - 2*m1*sum_k cube_k*vel_k + m1^2 * sum_k cube_k
            # We already have:
            #   S0 = sum_k cube_k      (== moment0 / vdelt3)
            #   S1 = sum_k cube_k*vel_k (== weighted_sum / vdelt3)
            # We'll compute S2 = sum_k cube_k * vel_k^2 via chunking
            S0 = moment0 / vdelt3               # shape (y,x)
            S1 = weighted_sum / vdelt3         # shape (y,x)
            # compute S2
            S2 = numpy.zeros((sub_ysize, sub_xsize), dtype=numpy.float64)
            vel2 = vel * vel
            for z0 in range(0, z, g_z_chunk_size):
                z1 = min(z, z0 + g_z_chunk_size)
                cz = z1 - z0
                chunk = numpy.nan_to_num(_sub_cube[z0:z1, :, :], nan=0.0)
                vel2_block = vel2[z0:z1].reshape((cz,1,1))
                S2 += numpy.nansum(chunk * vel2_block, axis=0)
                del chunk, vel2_block
            S2 *= vdelt3

            # numerator = vdelt3 * (S2/vdelt3 - 2*m1*S1/vdelt3 + m1^2*S0/vdelt3)
            # Simplify: numerator = S2 - 2*m1*S1 + m1^2 * S0    (all shapes broadcast)
            numerator = S2 - 2.0 * moment1_no_nans * S1 + (moment1_no_nans * moment1_no_nans) * S0

            # denominator safe counts are S0 (but S0 is sum over cube; if zero -> avoid divide)
            # moment2 = sqrt( numerator / S0 )? Wait original used sqrt(sum of squared diffs / counts)
            # In your original code: numerator was nansum(weighted_diff_squared, axis=0) * vdelt3
            # and: moment2 = numerator / moment0  (moment0 = S0 * vdelt3) -> numerator/moment0
            # Our numerator here equals the numerator used above. So:
            # moment2 = numerator / moment0
            with numpy.errstate(invalid='ignore', divide='ignore'):
                moment2 = numpy.divide(numerator, moment0, out=numpy.zeros_like(numerator), where=(moment0 != 0))
            # Now moment2 is variance-like. If you originally expected standard deviation (sqrt),
            # check original code: it did sqrt on sum_squared / counts before for order 6.
            # In your earlier code you set moment2 = numpy.divide(numerator, moment0,...).
            # So keep that behavior (it matches current code).
            # If you need sqrt, take np.sqrt(moment2) here.

            moment2_no_nans = numpy.nan_to_num(moment2, nan=0.0, copy=False)
            # store
            sub_mommaps[2][:,:] = moment2_no_nans.astype(numpy.float32)

            # free temps
            del S0, S1, S2, numerator, moment2, moment2_no_nans

        # free
        del moment0, weighted_sum, moment1, moment1_no_nans

    # ---- moments 6,8,10 (statistics across finite values) ----
    # Avoid making valid_data = where(isfinite, cube, 0) full copy.
    # We can compute per-pixel:
    #   valid_counts = sum(isfinite(cube), axis=0)
    #   sum_squared = nansum(cube**2, axis=0)
    #   max = nanmax(cube, axis=0)
    #   min = nanmin(cube, axis=0)
    # All done by chunking to avoid full temporaries.

    if any(m in _order_values for m in (6,8,10)):
        # initialize accumulators
        valid_counts = numpy.zeros((sub_ysize, sub_xsize), dtype=numpy.int64)
        sum_squared = numpy.zeros((sub_ysize, sub_xsize), dtype=numpy.float64)
        # For min/max we need initial values
        current_max = numpy.full((sub_ysize, sub_xsize), -numpy.inf, dtype=numpy.float64)
        current_min = numpy.full((sub_ysize, sub_xsize), numpy.inf, dtype=numpy.float64)

        for z0 in range(0, z, g_z_chunk_size):
            z1 = min(z, z0 + g_z_chunk_size)
            chunk = numpy.nan_to_num(_sub_cube[z0:z1, :, :], nan=0.0)    # shape (cz, y, x)
            # Count finite in chunk
            # np.isfinite(chunk) creates a chunk-sized boolean temporarily (ok)
            finite_mask = numpy.isfinite(chunk)
            # sum over z axis (axis=0) -> update per-pixel counts
            valid_counts += numpy.sum(finite_mask, axis=0).astype(numpy.int64)
            # sum of squares ignoring NaN -> use nansum on chunk**2
            # Do the squaring in float64 to avoid overflow: cast chunk to float64 first
            chunk_sq = numpy.square(chunk.astype(numpy.float64), dtype=numpy.float64)
            sum_squared += numpy.nansum(chunk_sq, axis=0)
            # update min/max ignoring NaNs: use nanmin/nanmax on chunk then compare with current
            # But nanmin on a chunk that is all NaNs yields nan; skip those
            # Use np.nanmin/np.nanmax per chunk
            chunk_min = numpy.nanmin(chunk, axis=0)
            chunk_max = numpy.nanmax(chunk, axis=0)
            # Where chunk_min is finite, update current_min
            mask_min = ~numpy.isnan(chunk_min)
            if numpy.any(mask_min):
                # only update where chunk has finite values
                current_min[mask_min] = numpy.minimum(current_min[mask_min], chunk_min[mask_min])
            mask_max = ~numpy.isnan(chunk_max)
            if numpy.any(mask_max):
                current_max[mask_max] = numpy.maximum(current_max[mask_max], chunk_max[mask_max])

            # free temporaries for this chunk
            del chunk, finite_mask, chunk_sq, chunk_min, chunk_max, mask_min, mask_max

        # Now we have per-pixel accumulators; produce outputs
        if 6 in _order_values:
            # safe_counts (avoid divide by zero)
            safe_counts = numpy.where(valid_counts == 0, 1, valid_counts)
            # sum_squared currently is sum of squares (already float64)
            # moment6 defined in your snippet as sqrt(sum_squared / safe_counts)
            sub_mommaps[6][:,:] = numpy.sqrt(sum_squared / safe_counts).astype(numpy.float32)
            del safe_counts

        if 8 in _order_values:
            # replace -inf with 0 for positions with no valid data (original used nan_to_num?)
            max_out = numpy.where(numpy.isfinite(current_max), current_max, 0.0)
            sub_mommaps[8][:,:] = max_out.astype(numpy.float32)

        if 10 in _order_values:
            min_out = numpy.where(numpy.isfinite(current_min), current_min, 0.0)
            sub_mommaps[10][:,:] = min_out.astype(numpy.float32)

        # free
        del valid_counts, sum_squared, current_min, current_max

    # Compute statistics
    mins, maxs, means, rms, std_devs = {}, {}, {}, {}, {}
    for moment_order in _order_values:
        # Compute stats for each moment map
        mins[moment_order], maxs[moment_order], means[moment_order], rms[moment_order], std_devs[moment_order] = array_stats_chunked(sub_mommaps[moment_order])
    # array_stats() already applies MPI reduction, so now every process has the same values

    # Convert to VTK images

    # Each process has its sub_mommaps, which are 2D numpy arrays
    # We need to convert them to VTK images and gather them to root
    # Since we split the cube in XY sectors, we need to adjust the origin of each sub-image
    # Determine start/end coordinates for each node based on its rank
    nodeRow = g_rank // g_splitcols
    nodeCol = g_rank % g_splitcols
    startX = nodeCol * sub_xsize
    startY = nodeRow * sub_ysize
    endX = startX + sub_xsize + mpifits_config.SECTOR_OVERLAP_PIXELS    # We need a small overlap to avoid gaps
    if (endX > sub_xsize): endX = sub_xsize
    endY = startY + sub_ysize + mpifits_config.SECTOR_OVERLAP_PIXELS
    if (endY > sub_ysize): endY = sub_ysize
    # Create VTK images for each moment map amd adjust their origin
    sub_images_data = {i: None for i in valid_orders}
    for moment_order in _order_values:
        sub_image_data = array2D_to_vtk_image(sub_mommaps[moment_order])
        sub_image_data.SetOrigin(startX, startY, 0.0)  # Set origin based on node position
        sub_image_data.SetSpacing(1.0, 1.0, 1.0)
        sub_images_data[moment_order] = sub_image_data
    # Gather sub-images to root
    collected_images_data = {i: None for i in valid_orders}
    mmap_images = {i: None for i in valid_orders}
    for moment_order in _order_values:
        sub_image_data = sub_images_data[moment_order]
        collected_images_data[moment_order] = g_comm.gather(sub_image_data, root=0)
    # Combine sub-images into full images (by root)
    if g_rank == 0:
        full_images_structures = {}
        for moment_order in _order_values:
            full_images_structures[moment_order] = vtk.vtkImageAppend()            
            # XY reconstruction: we build horizontal strips from chunks and then append them vertically
            # (since vtkImageAppend only appends along one axis)
            full_images_structures[moment_order].SetAppendAxis(1)   # Build full image appending along Y axis
            # We will append horizontal strips to this structure
            tile_number = 0
            # Build current row, appending horizontal tiles:
            imageRow = vtk.vtkImageAppend()
            imageRow.SetAppendAxis(0)   # Build row appending along X axis
            for chunk in collected_images_data[moment_order]:
                currentRow = tile_number // g_splitcols
                currentCol = tile_number % g_splitcols
                if currentCol == 0: # New row
                    if (currentRow != 0):
                        # We just completed a strip: append as a row to full image
                        image_row_data = imageRow.GetOutput()
                        full_images_structures[moment_order].AddInputData(image_row_data)
                        # We are omitting the Update() here, as it is done at the end. Faster and seems to work fine
                    # Create a new horizontal strip
                    imageRow = vtk.vtkImageAppend()
                    imageRow.SetAppendAxis(0)
                    # End new row
                # Append tile horizontally to current strip (row)
                imageRow.AddInputData(chunk)
                imageRow.Update()
                tile_number += 1
            # We looped over all the chunks: append last row to full image
            image_row_data = imageRow.GetOutput()
            full_images_structures[moment_order].AddInputData(image_row_data)
            # Update full image structure and get resulting VTK image            
            full_images_structures[moment_order].Update()                    
            mmap_images[moment_order] = full_images_structures[moment_order].GetOutput()
            full_image_dimensions = mmap_images[moment_order].GetDimensions()
            if (full_image_dimensions > (g_cube_xsize, g_cube_ysize, g_cube_zsize)):
                # Need to compensate for overlap
                dx = full_image_dimensions[0] - g_cube_xsize
                dy = full_image_dimensions[1] - g_cube_ysize     
                extractor = vtk.vtkExtractVOI()
                extractor.SetInputData(mmap_images[moment_order])
                # VOI is 0-based, so we need to subtract 1 from the end
                dimX = full_image_dimensions[0] - 1 - dx
                dimY = full_image_dimensions[1] - 1 - dy
                #print("Extracting VOI: ", str(0), str(dimX), str(0), str(dimY))
                extractor.SetVOI(0, dimX, 0, dimY, 0, full_image_dimensions[2] - 1)
                extractor.Update()
                mmap_images[moment_order] = extractor.GetOutput()
                if (mpifits_config.TRANSFORM_VTI):
                    # Apply FITS transform to the VTK image
                    transformed_image = transform_vtkimage(mmap_images[moment_order], 
                                                           _transform_values['CDELT1'], 
                                                           _transform_values['CRPIX1'],
                                                           _transform_values['CRVAL1'],
                                                           _transform_values['CDELT2'],
                                                           _transform_values['CRPIX2'], 
                                                           _transform_values['CRVAL2'])
                    mmap_images[moment_order] = transformed_image
        # Now we have full VTK images in mmap_images
    return mmap_images, mins, maxs, means, rms, std_devs


def save_vtk_image_planes_with_stats(_sub_image_data, _transform_values, _save_planes_as_vti, _save_planes_as_png, _save_planes_stats):
    global g_comm, g_rank
    global g_cube_xsize, g_cube_ysize, g_cube_zsize

    if (_save_planes_as_vti == False) and (_save_planes_as_png == False) and (_save_planes_stats == False):
        # No output requested
        # Should not occur (caller checks this) but let's be safe
        if (g_rank == 0):
            message = "Warning: No slice output requested, nothing to do"
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        return  
    folder = create_output_folder(mpifits_config.SLICES_SUBFOLDER)
    # Ensure valid image
    if _sub_image_data is None or _sub_image_data.GetDimensions() == (0, 0, 0):
        message = "Error: Invalid image data, cannot extract planes"
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
        return
    sub_xsize, sub_ysize, sub_zsize = _sub_image_data.GetDimensions()    
    if (g_rank == 0):
        message = "Extracting " + str(sub_zsize) + " planes from image"
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
    # Extract each slice using vtkImageReslice (more reliable than vtkExtractVOI)
    # Note that each process will extract its own slice portion (so we don't need the full image to extract Z planes)
    for z in range(sub_zsize):
        reslice = vtk.vtkImageReslice()
        reslice.SetInputData(_sub_image_data)
        reslice.SetOutputDimensionality(2)  # Extract a 2D slice
        reslice.SetResliceAxesOrigin(0, 0, z)  # Set slice position
        reslice.Update()
        slice_data = reslice.GetOutput()
        if slice_data is None or slice_data.GetDimensions() == (0, 0, 0):
            if (g_rank == 0):
                message = "Warning: Extracted slice at Z=" + str(z) + " is invalid, skipping..."
                update_progress_log(message)
                if (mpifits_config.VERBOSE_LEVEL > 0):
                    print(message)
            continue
        if (_save_planes_stats == True):
            # Convert to numpy array
            slice_array = numpy_support.vtk_to_numpy(slice_data.GetPointData().GetScalars())
            # Evaluate min/max/mean/rms/stddev
            min_value, max_value, mean_value, rms_value, stddev_value = array_stats_chunked(slice_array)
            # Values are already reduced by array_stats(), so now every process has the same values
            # Save stats to JSON file
            if (g_rank == 0):
                append_plane_stats_json(z, min_value, max_value, mean_value, rms_value, stddev_value)            
        if (_save_planes_as_png == True) or (_save_planes_as_vti == True):
            nodeRow = g_rank // g_splitcols
            nodeCol = g_rank % g_splitcols
            startX = nodeCol * sub_xsize
            startY = nodeRow * sub_ysize
            endX = startX + sub_xsize + mpifits_config.SECTOR_OVERLAP_PIXELS    # We need a small overlap to avoid gaps
            if (endX > sub_xsize): endX = sub_xsize
            endY = startY + sub_ysize + mpifits_config.SECTOR_OVERLAP_PIXELS
            if (endY > sub_ysize): endY = sub_ysize
            slice_data.SetOrigin(startX, startY, 0.0)  # Set origin based on node position
            slice_data.SetSpacing(1.0, 1.0, 1.0)

            # Gather sub-slices
            collected_slice_data = g_comm.gather(slice_data,root=0)
            # NOTE: under the hood, slice_data is serialized (and deserialized) by pickle,
            # thus the need to import vtkmodules.util.pickle_support, which adds appropriate marshalling
            # to VTK stuff. So no, it's not a useless import, despite what the IDE thinks!
            # NOTE: data are gathered in rank order (par. 5.5 of MPI specification), so we know the original position
            #       of each chunk    
            if (g_rank == 0): # Root process creates the full slice from collected data
                full_slice_structure = vtk.vtkImageAppend()
                # Append rows along Y axis:
                full_slice_structure.SetAppendAxis(1)   # 0 = X, 1 = Y
                tile_number = 0
                # Build current row, appending horizontal tiles:
                imageRow = vtk.vtkImageAppend()
                imageRow.SetAppendAxis(0)   # Build row appending along X axis
                for chunk in collected_slice_data:
                    currentRow = tile_number // g_splitcols
                    currentCol = tile_number % g_splitcols
                    if currentCol == 0: # New row
                        if (currentRow != 0):
                            # We just completed a strip: append as a row to full image
                            image_row_data = imageRow.GetOutput()
                            full_slice_structure.AddInputData(image_row_data)
                            # We are omitting the Update() here, as it is done at the end. Faster and seems to work fine
                        # Create a new horizontal strip
                        imageRow = vtk.vtkImageAppend()
                        imageRow.SetAppendAxis(0)
                        # End new row
                    # Append tile horizontally to current strip (row)
                    imageRow.AddInputData(chunk)
                    imageRow.Update()
                    tile_number += 1
                # We looped over all the chunks: append last row to full image
                image_row_data = imageRow.GetOutput()
                full_slice_structure.AddInputData(image_row_data)
                # Get VTK Image from reconstructed structure
                full_slice_structure.Update()
                full_slice_image_data = full_slice_structure.GetOutput()
                # Overlap compensation
                full_image_dimensions = full_slice_image_data.GetDimensions()
                if (full_image_dimensions > (g_cube_xsize, g_cube_ysize, sub_zsize)):
                    # Need to compensate for overlap
                    dx = full_image_dimensions[0] - g_cube_xsize
                    dy = full_image_dimensions[1] - g_cube_ysize     
                    extractor = vtk.vtkExtractVOI()
                    extractor.SetInputData(full_slice_image_data)
                    # VOI is 0-based, so we need to subtract 1 from the end
                    dimX = full_image_dimensions[0] - 1 - dx
                    dimY = full_image_dimensions[1] - 1 - dy
                    #print("Extracting VOI: ", str(0), str(dimX), str(0), str(dimY))
                    extractor.SetVOI(0, dimX, 0, dimY, 0, full_image_dimensions[2] - 1)
                    extractor.Update()
                    full_slice_image_data = extractor.GetOutput()
                if (mpifits_config.TRANSFORM_VTI):
                    # Apply FITS transform to the VTK image
                    transformed_image = transform_vtkimage(full_slice_image_data, 
                                                           _transform_values['CDELT1'], 
                                                           _transform_values['CRPIX1'],
                                                           _transform_values['CRVAL1'],
                                                           _transform_values['CDELT2'],
                                                           _transform_values['CRPIX2'], 
                                                           _transform_values['CRVAL2'])
                    full_slice_image_data = transformed_image

                if (_save_planes_as_vti):
                    # Save extracted slice as VTI
                    writer = vtk.vtkXMLImageDataWriter()
                    value_string = "z" + str(z)    # 'z' for Z value of the plane
                    folder = create_output_folder(mpifits_config.SLICES_SUBFOLDER)
                    output_filename = create_output_filename(value_string, 'VTI')
                    output_filename = os.path.join(folder, output_filename)
                    writer = vtk.vtkXMLImageDataWriter()
                    writer.SetFileName(output_filename)
                    writer.SetInputData(full_slice_image_data)
                    writer.SetDataModeToBinary()
                    message = "Saving " + output_filename
                    update_progress_log(message)
                    if (mpifits_config.VERBOSE_LEVEL > 0):
                        print(message)
                    writer.Write()  
                if (_save_planes_as_png):
                    value_string = "z" + str(z)    # 'z' for Z value of the plane
                    # VTK images need to be mapped for PNG conversion
                    cast = vtk.vtkImageCast()
                    cast.SetInputData(full_slice_image_data)
                    cast.SetOutputScalarTypeToUnsignedChar()  # Convert for PNG compatibility
                    cast.Update()
                    # Save as PNG
                    png_writer = vtk.vtkPNGWriter()
                    folder = create_output_folder(mpifits_config.SLICES_SUBFOLDER)
                    output_filename = create_output_filename(value_string, 'PNG')
                    output_filename = os.path.join(folder, output_filename)
                    png_writer.SetFileName(output_filename)
                    png_writer.SetInputConnection(cast.GetOutputPort())
                    message = "Saving " + output_filename
                    update_progress_log(message)
                    if (mpifits_config.VERBOSE_LEVEL > 0):
                        print(message)
                    png_writer.Write()
            # End root code
        # End if save planes
    # End loop over slices
    if (g_rank == 0):
        save_planes_stats_json()  # Finalize slice-stats JSON file


def save_vtk_image_as_vti(_image_data):
    global g_rank
    if (g_rank == 0):   # Caller already restricts to rank 0 but let's be safe
        output_filename = create_output_filename('', 'VTI')
        writer = vtk.vtkXMLImageDataWriter()
        writer.SetFileName(output_filename)
        writer.SetInputData(_image_data)
        writer.SetDataModeToBinary()
        writer.Write()  # Note: it is not convenient to compress VTIs


def save_vtk_momentmap(_image_data, _map_order):
    global g_rank
    if (g_rank == 0):   # Caller already restricts to rank 0 but let's be safe
        folder = create_output_folder(mpifits_config.MOMENTS_SUBFOLDER)
        # Save as both VTI and PNG        
        output_filename = create_output_filename('m' + str(_map_order), 'VTI')
        output_filename = os.path.join(folder, output_filename)
        writer = vtk.vtkXMLImageDataWriter()
        writer.SetFileName(output_filename)
        writer.SetInputData(_image_data)
        writer.SetDataModeToBinary()
        writer.Write()  # Maybe moment map could be compressed efficiently? TODO        
        # We do not save PNGs for moment maps for the time being: not required

        # # VTK images need to be mapped for PNG conversion
        # cast = vtk.vtkImageCast()
        # cast.SetInputData(_image_data)
        # cast.SetOutputScalarTypeToUnsignedChar()  # Convert for PNG compatibility
        # cast.Update()
        # # Save as PNG
        # png_writer = vtk.vtkPNGWriter()
        # output_filename = create_output_filename('m'+str(_map_order), 'PNG')
        # output_filename = os.path.join(folder, output_filename)
        # png_writer.SetFileName(output_filename)
        # png_writer.SetInputConnection(cast.GetOutputPort())
        # png_writer.Write()


# Save 3D isocontour as .vtp polydata file and update threshold values (JSON)
def save_vtk_poly_as_vtp(_poly_data, _contour_index, _contour_threshold_value):
    global g_rank
    if (g_rank == 0):   # Caller already restricts to rank 0 but let's be safe
        folder = create_output_folder(mpifits_config.ISOCONTOURS_SUBFOLDER)
        threshold_value_string = str(round(_contour_threshold_value, mpifits_config.VTP_THRESHOLD_DECIMALS))
        index_value_string = f"t_{_contour_index}"
        output_filename = create_output_filename(index_value_string, 'VTP')
        output_filename = os.path.join(folder, output_filename)
        json_filename = create_output_filename('thresholds', 'json')
        json_filename = os.path.join(folder, json_filename)
        # Save polydata as VTP
        writer = vtk.vtkXMLPolyDataWriter()
        try:
            writer.SetFileName(output_filename)
            writer.SetInputData(_poly_data)
            writer.SetDataModeToBinary()
            writer.SetCompressorTypeToLZMA()
            writer.SetCompressionLevel(mpifits_config.VTP_COMPRESSION_LEVEL)
            writer.Write()
        except Exception as e:
            message = "Error: Failed to save VTP file " + output_filename + ": " + str(e)
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
            return        
        message = "Saved " + output_filename
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
        # Save threshold value to JSON file
        thresholds = {}
        # We don't use append, because it breaks JSON structure
        # Instead we load existing JSON, update it, and save it back
        # Load existing file if it exists
        if os.path.exists(json_filename):
            with open(json_filename, "r", encoding="utf-8") as f:
                try:
                    thresholds = json.load(f)
                except json.JSONDecodeError:
                    thresholds = {}        
        thresholds[str(_contour_index)] = _contour_threshold_value
        try:
            with open(json_filename, 'w', encoding='utf-8') as json_file:
                json.dump(thresholds, json_file, indent=2)
        except Exception as e:
            message = f"Error: Failed to save thresholds JSON file {json_filename}: {e}"
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
            return


#################################################################################################
# This is the one and only function called by main (jcli_mpi_FITS_render.py)
#################################################################################################
def process_json(_input_JSON_filename):
    global g_rank

    validate_input_json(_input_JSON_filename)   # Exits if fails
    try:
        ops_and_params = json.load(open(_input_JSON_filename))
    except json.JSONDecodeError as e:
        message = "Error: Invalid JSON file (decode error)" + format(e)
        if g_rank == 0:
            save_closing_json(False, mpifits_errcodes.ERRCODE_INPUT_JSON_ERROR, message)
            print(message)
        # Critical error
        sys.exit(1)

    jobid = ops_and_params["jobid"]
    fitsfile = ops_and_params["inputfile"]
    outfolder = ops_and_params["outputbasefolder"]
    save_header = ops_and_params["ops"]["jsonheader"]["save"]
    save_vti = ops_and_params["ops"]["vti"]["savefullimage"]
    save_vti_planes = ops_and_params["ops"]["vti"]["saveplanes"]
    save_planes_png = ops_and_params["ops"]["vti"]["saveplanespng"]
    contours = ops_and_params["ops"]["isocontour3d"]["save"]
    momentmaps = ops_and_params["ops"]["momentmaps"]["save"]
    momentmaps_orders = []
    if momentmaps == True:
        momentmaps_orders = ops_and_params["ops"]["momentmaps"]["orders"]
    autocontour = ops_and_params["ops"]["isocontour3d"]["autothreshold"]
    autocontour_steps = ops_and_params["ops"]["isocontour3d"]["autothresholdsteps"]
    autocontour_include_min = ops_and_params["ops"]["isocontour3d"]["autothresholdincludemin"]
    autocontour_include_max = ops_and_params["ops"]["isocontour3d"]["autothresholdincludemax"]
    fixed_contour_values = []
    if ops_and_params["ops"]["isocontour3d"]["fixedthresholds"] == True:
        fixed_contour_values = ops_and_params["ops"]["isocontour3d"]["fixedthresholdvalues"]

    process(jobid, fitsfile, outfolder, save_header, save_vti, save_vti_planes, save_planes_png,
            momentmaps, momentmaps_orders, 
            contours, autocontour, autocontour_steps, autocontour_include_min, autocontour_include_max, fixed_contour_values)
    return



# ************************************************************************************************
# ***** All the work is done here ****************************************************************
# 1. Extract "our" portion of source FITS file
# 2. Render "our" sub-cube as VTK Image / Polygon, with specified parameters
# Root process (rank = 0) saves header, collects and merges sub-images/sub-polygons, saves results
def process(_jobid, _inputFile, _outputBaseFolder, _save_header, _save_full_vti, _save_vti_planes, _save_pngs,
            _enable_moment_maps, _moment_orders, _enable_contours, _auto_contours, _auto_contour_steps, _auto_contour_include_min, _auto_contour_include_max,
            _fixed_contour_values):
    global g_comm, g_rank, g_size, g_nodes, g_RAM, g_splitcols, g_splitrows, g_datacube_min, g_datacube_max, g_datacube_mean
    global g_jobid_string, g_logfilename, g_outputbasefolder
    global g_cube_xsize, g_cube_ysize, g_cube_zsize

    g_nodes = get_nodes_count() # Number of different MPI nodes (server) allocated to this job
    # Note: g_size is total number of MPI processes (across all nodes): g_size = g_nodes * processes per node

    cdelt3 = 0.0

    # inputFile and outputBaseFolder are relative to shared file folder (shared folder mount point = DATA_BASEFOLDER)
    # Since the caller may not know "our" path to the shared folder, we join these values with DATA_BASEFOLDER
    inputFile = os.path.join(mpifits_config.DATA_BASEFOLDER, remove_leading_slash(_inputFile))
    outputBaseFolder = remove_leading_slash(_outputBaseFolder)
    # Save jobid and outputbasefolder as globals: handy for all processes to have jobid and outputbasefolder values
    g_jobid_string = clean_jobid(_jobid)
    g_outputbasefolder = os.path.join(mpifits_config.DATA_BASEFOLDER, outputBaseFolder)

    if g_rank == 0:
        create_output_folders()
        create_progress_log()
        message = f'MPI FITS rendering (v{MPI_FITS_RENDER_VERSION}) starting with {g_size} processes, {g_nodes} nodes; {g_RAM} MB RAM on root node'
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
        
    sleep(mpifits_config.WAIT_AFTER_FOLDER_CREATION_SECONDS)   # Necessary, we had filesystem issues and race conditions otherwise (strange but true)

    ##### Check input FITS #####
    if (inputFile == ''):
        if g_rank == 0:
            message = 'Input file not specified'
            update_progress_log(message)
            save_closing_json(False, mpifits_errcodes.ERRCODE_PARAMETER_ERROR, message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        sys.exit(1)  # Critical error. NOTE: exit() has to be performed by all processes, so check we are not in "rank 0" only
    if not os.path.exists(inputFile):
        if g_rank == 0:
            message = 'Input file: ' + inputFile + " does not exist"
            update_progress_log(message)
            save_closing_json(False, mpifits_errcodes.ERRCODE_FILE_NOT_FOUND, message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        sys.exit(1) # Critical error
    if (g_outputbasefolder != "") and (not os.path.exists(g_outputbasefolder)):
        if g_rank == 0:
            message = 'Output folder: ' + g_outputbasefolder + " does not exist"
            # Since output folder does not exist, save logs to current folder
            update_progress_log(message)
            save_closing_json(False, mpifits_errcodes.ERRCODE_FILE_NOT_FOUND, message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        sys.exit(1) # Critical error
    try:
        length = os.path.getsize(inputFile)
        if length > 0:
            if g_rank == 0:
                message = f'Input file {inputFile} exists, length = {length/1000000:.1f} MB'
                update_progress_log(message)
                if (mpifits_config.VERBOSE_LEVEL > 0):
                    print(message)
        else:
            if g_rank == 0:
                message = 'Input file: ' + inputFile + " exists but is empty"
                update_progress_log(message)
                save_closing_json(False, mpifits_errcodes.ERRCODE_FILE_NOT_FOUND, message)
                if (mpifits_config.VERBOSE_LEVEL > 0):
                    print(message)
            sys.exit(1)  # Critical error
    except OSError as e:
        if g_rank == 0:
            message = 'Input file: ' + inputFile + " does not exist or is non-accessible"
            update_progress_log(message)
            save_closing_json(False, mpifits_errcodes.ERRCODE_FILE_NOT_FOUND, message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        sys.exit(1) # Critical error
    ##### Check input values #####
    if (_enable_contours == True) and (_auto_contours == True) and (_auto_contour_steps < 1):
        if g_rank == 0:
            message = 'Autocontour steps must be greater than 0'
            update_progress_log(message)
            save_closing_json(False, mpifits_errcodes.ERRCODE_PARAMETER_ERROR, message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        sys.exit(1) # Critical error
    if ((_enable_contours == True) and (_auto_contours == True) and (_auto_contour_steps < 2)
        and (_auto_contour_include_min == True) and (_auto_contour_include_max == True)):
        if g_rank == 0:
            message = 'Autocontour steps must be at least 2 if including min and max values'
            update_progress_log(message)
            save_closing_json(False, mpifits_errcodes.ERRCODE_PARAMETER_ERROR, message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        sys.exit(1) # Critical error
    # Timestamp (used for execution time)
    now = datetime.now()
    # NOTE: things may get hairy if FITS file has multiple Header Units
    with fits.open(inputFile, memmap=True) as hdul:    # memmap=True avoids reading whole file into memory
        data = hdul[0].data       # Extract data pointer (numpy memmap array) from the primary HDU
        header = hdul[0].header     # Get the FITS header

    # Some general/preliminary operations are carried on by "root/master" process (rank = 0) only
    if g_rank == 0:
        if _save_header == True:
            update_progress_log('Saving FITS header as JSON')
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print("Saving FITS header as JSON")
            save_fits_header_as_json(header)            

    # We only manage 3 axis
    if data.shape[0] == 1:  # Sometimes the FITS array has 4 dimensions, with the first fixed at 1 (constant value)
        if g_rank == 0:
            update_progress_log('Reshaping source array in 3D')
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print("Reshaping source array in 3D")
        data = data.reshape(data.shape[1:])
    if len(data.shape) != 3:    # Critical error
        if g_rank == 0:
            message = "Number of axes =", len(data.shape), "is not supported: we only manage 3-axes data files or 4-axes if 4th dim holds a single constant value"
            update_progress_log(message)
            save_closing_json(False, mpifits_errcodes.ERRCODE_UNSUPPORTED_FITS, message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        sys.exit(1)  # Critical error
    # Bounding box size
    # NOTE: fits.open() returns a Numpy array
    # Numpy vs VTK:
    # X = Z
    # Y = Y
    # Z = X
    g_cube_zsize, g_cube_ysize, g_cube_xsize = data.shape # Numpy axes

    tune_memory_settings()

    if (g_rank == 0):
        message = f'Array block size tuned to {g_array_block_size} ({g_cube_xsize*g_cube_ysize*g_cube_zsize // g_array_block_size + 1} blocks), z_chunk_size tuned to {g_z_chunk_size} ({g_cube_zsize // g_z_chunk_size + 1} chunks)'
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)

    set_splitting(g_cube_xsize, g_cube_ysize) # Sets global rows/cols (tiles subdivision)

    # X size for each sub-cube
    sub_cube_Xsize = g_cube_xsize // g_splitcols  # "floor" integer division
    # Y size for each sub-cube
    sub_cube_Ysize = g_cube_ysize // g_splitrows  
    if (sub_cube_Xsize == 0) or (sub_cube_Ysize == 0):   # Critical error. TODO: just "discard" excess nodes?
        if g_rank == 0:
            message = 'Too many processes for this datacube size'
            update_progress_log(message)
            save_closing_json(False, mpifits_errcodes.ERRCODE_MPI_ERROR, message)
            print(message)
            MPI.Finalize()  # We are in root process. We have to stop all other MPI processes
            sys.exit(1)     # sys.exit() only stops this process (root)

    if g_rank == 0:
        message = 'Source datacube dimensions (x y z): ' + str(g_cube_xsize) + 'x' + str(g_cube_ysize) + 'x' + str(g_cube_zsize)
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
        message = 'Splitting datacube into ' + str(g_splitcols) + ' columns and ' + str(g_splitrows) + ' rows'
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
        message = 'Each sub-cube has size (XY): ' + str(sub_cube_Xsize) + 'x' + str(sub_cube_Ysize)
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)            

    # We need some header values for various operations
    transform_values = get_transform_values_from_header(header)
    if None in transform_values.values():
        if g_rank == 0:
            if (mpifits_config.TRANSFORM_VTP == True):
                message = "Error: transform values not found in FITS header"
                update_progress_log(message)
                if (mpifits_config.VERBOSE_LEVEL > 0):
                    print(message)
                save_closing_json(False, mpifits_errcodes.ERRCODE_INCOMPLETE_FITS_HEADER, message)
                MPI.Finalize()  # We are in root process. We have to stop all other MPI processes
                sys.exit(1)     # sys.exit() only stops this process (root)
            else:
                message = "Warning: transform values not found in FITS header, using default values"
                update_progress_log(message)
                if (mpifits_config.VERBOSE_LEVEL > 0):
                    print(message)

    cdelt3 = transform_values['CDELT3']
    if (cdelt3 == None):
        if g_rank == 0:
            message = "Warning: CDELT3 not found in FITS header, using default value of 1.0"
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        cdelt3 = 1.0
    crpix3 = transform_values['CRPIX3']
    if (crpix3 == None):
        if g_rank == 0:
            message = "Warning: CRPIX3 not found in FITS header, using default value of 1.0"
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        crpix3 = 1.0
    crval3 = transform_values['CRVAL3']
    if (crval3 == None):
        if g_rank == 0:
            message = "Warning: CRVAL3 not found in FITS header, using default value of 0.0"
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        crval3 = 0.0

    # 1. Extract current portion of original datacube

    # Calculate the XYZ range for this file, based upon our task_id
    # Calculate the X and Y range for this subcube
    nodeRow = g_rank // g_splitcols
    nodeCol = g_rank % g_splitcols
    # Calculate the size of the sub-cube for this node
    sub_cube_Zsize = g_cube_zsize  # We always use the whole Z axis
    # Calculate the start and end coordinates for this sub-cube
    # NOTE: we use "floor" division, so the last node may have a smaller sub-cube size
    startX = nodeCol * sub_cube_Xsize
    startY = nodeRow * sub_cube_Ysize
    endX = startX + sub_cube_Xsize + mpifits_config.SECTOR_OVERLAP_PIXELS    # We need a small overlap to avoid gaps
    if (endX > g_cube_xsize): endX = g_cube_xsize
    endY = startY + sub_cube_Ysize + mpifits_config.SECTOR_OVERLAP_PIXELS
    if (endY > g_cube_ysize): endY = g_cube_ysize
    # Now we actually read data from the original FITS file, in parallel-ish :) across all processes
    # Storage is still a bottleneck, but at least we don't read the whole file in memory for each process
    # and neither does root (as is the case for "root reads + scatters")
    sub_cube = data[:, startY:endY, startX:endX]  # Numpy axes are: Z, Y, X

    # Compute whole-cube stats (in parallel). These are always required
    if (g_rank == 0):
        message = ("Computing whole-cube stats")
        update_progress_log(message)
    if (mpifits_config.PROFILING == True):
        profile_start()
    cube_min, cube_max, cube_mean, cube_rms, cube_stddev = array_stats_chunked(sub_cube)
    # Since we already used reductions, every process has the same values
    if (mpifits_config.PROFILING == True):
        profile_stop("Global stats")
    if (g_rank == 0):
        # Save to global variables
        g_datacube_min = cube_min
        g_datacube_max = cube_max
        g_datacube_mean = cube_mean
        g_datacube_rms = cube_rms
        g_datacube_stddev = cube_stddev
        message = ("Global min/max/mean/rms/stddev: " + str(g_datacube_min) + ", " + str(g_datacube_max) + ", " 
                   + str(g_datacube_mean) + ", " + str(g_datacube_rms) + ", " + str(g_datacube_stddev))
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
        # Save to JSON file
        save_datacube_stats_json(g_datacube_min, g_datacube_max, g_datacube_mean, g_datacube_rms, g_datacube_stddev)

    if (_enable_moment_maps == True) and (_moment_orders != []):
        # User requested 2D moment maps        
        low_orders = [0, 1, 2]
        high_orders = [6, 8, 10]
        valid_orders = list(set(low_orders).union(high_orders))
        if (g_rank == 0):
            map_orders = []
            for order in _moment_orders:
                if (order in valid_orders):
                    map_orders.append(order)
                else:
                    message = "Error: Moment map order " + str(order) + " is not supported"
                    update_progress_log(message)
                    save_closing_json(False, mpifits_errcodes.ERRCODE_PARAMETER_ERROR, message)
                    if (mpifits_config.VERBOSE_LEVEL > 0):
                        print(message)
            # Broadcast map orders to all processes
            common_data = {'maporders':map_orders}
        else:
            common_data = None
        # Broadcast (root) and receive (other processes) common data
        common_data = g_comm.bcast(common_data, root=0)
        # Extract common data from structure
        map_orders = common_data['maporders']
        # Check if we need to compute moment maps
        if (map_orders != []):            
            if (g_rank == 0):
                message = ("Computing moment maps with stats")
                update_progress_log(message)
            if (mpifits_config.PROFILING == True):
                profile_start()
            maps, mins, maxs, means, rmss, stddev = moment_maps_with_stats_chunked(sub_cube, 
                                                            map_orders,
                                                            transform_values)
            # Save moment maps as VTI
            if (mpifits_config.PROFILING == True):
                profile_stop("Moment maps")
            if (g_rank == 0):
                for i in map_orders:
                    message = 'Saving moment map #' + str(i)
                    update_progress_log(message)
                    if (mpifits_config.VERBOSE_LEVEL > 0):
                        print(message)
                    save_vtk_momentmap(maps[i],i)
                    # Save moment map stats to JSON file
                    save_momentmap_stats_json(i, mins[i], maxs[i], means[i], rmss[i], stddev[i])
            
    # End if moment maps

    # FITS images have different Y orientation vs. VTK images
    # We should flip our datacube along Y axis
    #   sub_cube = sub_cube[:, ::-1, :]
    # but nobody seems to do that, so we don't, either

    # 2a. Create VTK 3D sub-image from sub-cube 3D array
    # This is needed if user asked for either full VTI, Zslices, isocontours
    if (g_rank == 0):
        message = 'Creating VTK structure from FITS data'
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
    #image_data = array_to_vtk_image_loop(sub_cube) # Slow, for debugging only
    # NOTE: image_data is a vtkImageData object, so X and Z axes are swapped vs. sub_cube
    if (mpifits_config.PROFILING == True):
        profile_start()
    image_data = array3D_to_vtk_image(sub_cube)
    if (mpifits_config.PROFILING == True):
        profile_stop("3D Array->VTK conversion")
    
    image_dimensions = image_data.GetDimensions()   
    if (mpifits_config.VERBOSE_LEVEL > 0): # NOTE: this is printed by all processes so enable only if verbose
        message = 'Sub-image dimensions: ' + str(image_dimensions)
        update_progress_log(message)
        print(message)

    # NOTE: at this point, sub_cube_*size is the original size of the sub data cube, but image_dimensions
    # also include the overlap

    # Set origin of sub-image
    image_data.SetOrigin(startX, startY, 0.0)
    image_data.SetSpacing(1.0, 1.0, 1.0)

    if (_save_vti_planes == True) or (_save_pngs == True):
        # Write .VTI slices to output files
        if (mpifits_config.PROFILING == True):
            profile_start()
        save_vtk_image_planes_with_stats(image_data, transform_values, _save_vti_planes, _save_pngs, True)
        if (mpifits_config.PROFILING == True):
            profile_stop("Save slices with stats")

    if (_save_full_vti == True):
        # User asked for VTI image, so we need to reconstruct the full image. This can be huge!
        # Also, it's easy to break the 2GB limit of the MPI message size!
        
        # Root process gathers all sub-image data from nodes
        # NOTE: gather() is blocking, no need for barrier()
        collected_image_data = g_comm.gather(image_data,root=0)
        # NOTE: under the hood, image_data is serialized (and deserialized) by pickle,
        # thus the need to import vtkmodules.util.pickle_support, which adds appropriate marshalling
        # to VTK stuff. So no, it's not a useless import, despite what the IDE thinks!
        # NOTE: data are gathered in rank order (par. 5.5 of MPI specification), so we know the original position
        #       of each chunk    
        if (g_rank == 0): # Root process creates the VTI from collected data
            # vtkImageAppend only works on a single axis unfortunately, so we need two nested cycles: one for rows, one for columns
            full_image_structure = vtk.vtkImageAppend()
            # Append rows along Y axis:
            full_image_structure.SetAppendAxis(1)   # 0 = X, 1 = Y
            tile_number = 0
            # Build current row, appending horizontal tiles:
            imageRow = vtk.vtkImageAppend()
            imageRow.SetAppendAxis(0)   # Build row appending along X axis
            for chunk in collected_image_data:
                currentRow = tile_number // g_splitcols
                currentCol = tile_number % g_splitcols
                if currentCol == 0: # New row
                    if (currentRow != 0):
                        # We just completed a strip: append as a row to full image
                        image_row_data = imageRow.GetOutput()
                        full_image_structure.AddInputData(image_row_data)
                        # We are omitting the Update() here, as it is done at the end. Faster and seems to work fine
                    # Create a new horizontal strip
                    imageRow = vtk.vtkImageAppend()
                    imageRow.SetAppendAxis(0)
                    # End new row case
                # Append tile horizontally to current strip (row)
                imageRow.AddInputData(chunk)
                imageRow.Update()
                tile_number += 1
            # We looped over all the chunks: append last row to full image
            image_row_data = imageRow.GetOutput()
            full_image_structure.AddInputData(image_row_data)
            # Update full image structure and get resulting VTK image
            full_image_structure.Update()                    
            full_image_data = full_image_structure.GetOutput()
            # We may need to compensate for overlap, so check final image dimensions
            full_image_dimensions = full_image_data.GetDimensions()
            if (full_image_dimensions > (g_cube_xsize, g_cube_ysize, g_cube_zsize)):
                # Need to compensate for overlap
                dx = full_image_dimensions[0] - g_cube_xsize
                dy = full_image_dimensions[1] - g_cube_ysize                
                extractor = vtk.vtkExtractVOI()
                extractor.SetInputData(full_image_data)
                # VOI is 0-based, so we need to subtract 1 from the end
                dimX = full_image_dimensions[0] - 1 - dx
                dimY = full_image_dimensions[1] - 1 - dy
                #print("Extracting VOI: ", str(0), str(dimX), str(0), str(dimY))
                extractor.SetVOI(0, dimX, 0, dimY, 0, image_dimensions[2] - 1)
                extractor.Update()
                full_image_data = extractor.GetOutput()
                full_image_dimensions = full_image_data.GetDimensions()
            message = 'Resulting VTK image dimensions: ' + str(full_image_dimensions)
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
            # Write .VTI to output file
            update_progress_log('Saving VTI')
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print('Saving VTI')
            save_vtk_image_as_vti(full_image_data)
        # End specific code for root process (VTI)        
    # End if user asked for full VTI image
    
    # ** 3D isocontours **
    if (_enable_contours == True):
        if (g_rank == 0):
            contour_values = [] # This will hold both auto values and user-specified values
            # First step: auto threshold values, if requested
            # Note: threshold has to be the same for all sub-cubes, so it has to be evaluated before splitting in sub-cubes
            if (_auto_contours == True):   # we divide data range in steps, so we need min and max
                range_min = 3.0 * g_datacube_rms    # As per Visual Analytics "legacy" tool
                range_max = g_datacube_max
                steps = _auto_contour_steps
                if (_auto_contour_include_min == True) and (_auto_contour_include_max == True):
                    steps -= 1
                if (_auto_contour_include_min == False) and (_auto_contour_include_max == False):
                    steps += 1
                if (_auto_contour_include_min == True):
                    start_index = 0
                else:
                    start_index = 1
                if (_auto_contour_include_max == True):
                    end_index = steps + 1
                else:
                    end_index = steps
                # We add the auto-generated values
                stepsize = (range_max - range_min) / steps
                for i in range(start_index, end_index):
                    contour_values.append(range_min + i * stepsize)
            # Now add user-speficied values
            for val in _fixed_contour_values:
                contour_values.append(val)
            # All processes need to know the contour values: root sends them to all others
            common_data = {'contour':_enable_contours,'contvalues':contour_values}
        else:   # Non-root
            common_data = None
        # Broadcast (root) and receive (other processes) common data
        common_data = g_comm.bcast(common_data, root=0)
        # Extract common data from structure
        contour_filter_values = common_data['contvalues']
        enable_contours = common_data['contour']
    else:
        contour_filter_values = []
        enable_contours = False        

    # 2b. Create sub-surface (3D isocontour)
    # We don't need the full reconstructed image: each process creates its own isocontour portion from its own image portion
    if (enable_contours == True) and len(contour_filter_values) > 0:
        # Create an isocontour plot (same-intensity surface)
        contours = len(contour_filter_values)
        if (g_rank == 0):
            isocontours_start_time = datetime.now()
            message = f'Creating {contours} 3D isosurfaces'
            update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)
        for contour_index, contour_filter_value in enumerate(contour_filter_values):
            if (mpifits_config.PROFILING == True):
                profile_start()
            contour_filter = vtk.vtkFlyingEdges3D() # Should be more efficient than vtkContourFilter()
            contour_filter.SetInputData(image_data)
            contour_filter.SetValue(0, contour_filter_value)
            contour_filter.ComputeNormalsOn()
            contour_filter.Update()
            sub_poly = contour_filter.GetOutput()
            del contour_filter
            if (g_rank == 0):
                message = f'Creating isosurface {contour_index + 1}/{contours}, value = {contour_filter_value}'
                update_progress_log(message)
                if (mpifits_config.VERBOSE_LEVEL > 0):
                    print(message)
            cells = sub_poly.GetNumberOfCells()            
            memory_MBs = sub_poly.GetActualMemorySize()/1024  
            # Al processes need total_cells, but only root needs total_memory_MBs
            total_cells = g_comm.allreduce(cells, op=MPI.SUM)  # Total number of cells across all processes
            total_memory_MBs = g_comm.reduce(memory_MBs, op=MPI.SUM)  # Total memory across all processes
            if (g_rank == 0): 
                message = f'Contour has {total_cells} cells. Total estimated memory: {total_memory_MBs:.1f} MB'
                update_progress_log(message)
            if (mpifits_config.VERBOSE_LEVEL > 0):
                print(message)            
            if (total_cells > mpifits_config.VTP_MAX_POLYS * mpifits_config.VTP_POLYS_REDUCTION_THRESHOLD):                
                target_factor = 1 - mpifits_config.VTP_MAX_POLYS / (total_cells)   # The weird way VTK target factor works:
                if target_factor < 0.0:                             # it is the fraction of polygons to be *removed*
                    target_factor = 0.0                             # so 0.9 means "remove 90% of polygons" (keep 10%)
                if (g_rank == 0): 
                    message = f'High polygons count for contour value {contour_filter_value}: complexity will be reduced by {100*target_factor:.1f}%'
                    update_progress_log(message)
                    if (mpifits_config.VERBOSE_LEVEL > 0):
                        print(message)
                if (sub_poly.GetNumberOfCells() > mpifits_config.VTP_MIN_POLYS_FOR_REDUCTION):
                    reduced_sub_poly = poly_reduction(sub_poly, target_factor)
                    del sub_poly
                    sub_poly = reduced_sub_poly
                cells = sub_poly.GetNumberOfCells()                
                memory_MBs = sub_poly.GetActualMemorySize()/1024  
                total_cells = g_comm.allreduce(cells, op=MPI.SUM)
                total_memory_MBs = g_comm.reduce(memory_MBs, op=MPI.SUM)
                if (g_rank == 0):
                    message = f'After reduction: total cells = {total_cells}, new estimated memory: {total_memory_MBs:.1f} MB'
                    update_progress_log(message)
                    if (mpifits_config.VERBOSE_LEVEL > 0):
                        print(message)            
            if (mpifits_config.PROFILING == True):
                profile_stop("Sub-isocontour extraction (+ reduction)")
            if (mpifits_config.PROFILING == True):
                profile_start()
            # Gather sub-isocontours from all processes
            try:        
                # MPI.gather() has a 2GB limit for the message size (since mpi4py 4.1 + gcc uses MPI v3), 
                # so we use our chunked gather function
                collected_poly_data = gather_polydata_safe(sub_poly, _root=0, _compress=True)
                del sub_poly
            except Exception as e:
                collected_poly_data = None
                if (g_rank == 0):
                    message = f"Error: Failed to gather isocontour data for contour value {contour_filter_value}: {e}"
                    update_progress_log(message)
                    if (mpifits_config.VERBOSE_LEVEL > 0):
                        print(message)                                
            if (mpifits_config.PROFILING == True):
                profile_stop("Gathering sub-isocontours")
            if (mpifits_config.PROFILING == True):
                profile_start()
            if (g_rank == 0): # Root process creates the full isosurface, transforms it, and saves it as VTP
                if (collected_poly_data != None):
                    full_poly_structure = vtk.vtkAppendPolyData()
                    for chunk in collected_poly_data:
                        full_poly_structure.AddInputData(chunk)
                    # Get polymesh from reconstructed structure
                    full_poly_structure.Update()
                    full_poly_data = full_poly_structure.GetOutput() # Now we have a vtkPolyData
                    del full_poly_structure
                    if full_poly_data.GetNumberOfCells() == 0:
                        message = 'Warning: empty isocontour surface for threshold value ' + str(contour_filter_value)
                        update_progress_log(message)
                        if (mpifits_config.VERBOSE_LEVEL > 0):
                            print(message)
                    if (mpifits_config.TRANSFORM_VTP == True):
                        # Transform polymesh according to FITS header values
                        message = 'Transforming VTP to WCS coordinates'
                        update_progress_log(message)
                        if (mpifits_config.VERBOSE_LEVEL > 0):
                            print(message)
                        full_poly_data = transform_vtp(full_poly_data, 
                                                    transform_values['CDELT1'], 
                                                    transform_values['CRPIX1'], 
                                                    transform_values['CRPIX2'], 
                                                    transform_values['CRVAL1'], 
                                                    transform_values['CRVAL2'])
                    message = f'Saving VTP for contour value: {contour_filter_value}'
                    update_progress_log(message)
                    if (mpifits_config.VERBOSE_LEVEL > 0):
                        print(message)
                    save_vtk_poly_as_vtp(full_poly_data, contour_index, contour_filter_value)
                else:
                    message = f"Skipped isocontour because of previous error"
                    update_progress_log(message)
                    if (mpifits_config.VERBOSE_LEVEL > 0):
                        print(message)                                
            # End specific code for root process (VTP)
            if (mpifits_config.PROFILING == True):
                profile_stop("VTP saved")
        # End n-th contour
    # End create contours

    if (g_rank == 0):
        isocontours_seconds = (datetime.now() - isocontours_start_time).total_seconds()
        message = f'3D isocontours completed in {isocontours_seconds} seconds'
        update_progress_log(message)
        elapsed = datetime.now() - now
        message = f'Processing of {_inputFile} of size {length/1000000:.1f} MB completed successfully in {elapsed} (hh:mm:ss.us)'
        update_progress_log(message)
        if (mpifits_config.VERBOSE_LEVEL > 0):
            print(message)
        save_closing_json(True, 0, message)

    return