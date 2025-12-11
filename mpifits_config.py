# Configuration file for mpi_FITS_render.py
# Last mod 20251113-1

# JSON schema for input JSON
INPUT_JSON_SCHEMA = "input_schema.json"

# Output-related settings
DATA_BASEFOLDER = "/mnt/beegfs/astrodata" # Base folder. Joined with "inputfile" parameter from input JSON
OUTPUT_DEFAULT_FILENAME = "mpi_default_outfile"
OUTPUT_JSON_DEFAULT_FILENAME = "mpi_output.json"
SAVE_IN_JOBID_SUBFOLDER = False  # If True, output files are created in a subfolder named after the jobid
USE_JOBID_IN_FILENAME = False
WAIT_AFTER_FOLDER_CREATION_SECONDS = 0.5
MOMENTS_SUBFOLDER = "moments"
ISOCONTOURS_SUBFOLDER = "isocontours"
LOGS_SUBFOLDER = "logs"
CUBE_SUBFOLDER = "cube"
SLICES_SUBFOLDER = "slices"

# Processing settings
ARRAY_DEFAULT_BLOCK_SIZE = 50000000     # N. elements to process at once in array_stats() (to reduce memory usage)
                                        # Approx 3*ARRAY_BLOCK_SIZE * 8 bytes (float64) of temporary memory is used
ARRAY_DEFAULT_Z_CHUNK_SIZE = 500        # N. planes to process at once in moment maps (to reduce memory usage)
                                        # Approx ARRAY_DEFAULT_Z_CHUNK_SIZE * cube_xsize * cube_ysize * 8 bytes (float64) 
                                        # of temporary memory is used
SECTOR_OVERLAP_PIXELS = 1
VTP_COMPRESSION_LEVEL = 0       # lzma compression: 0 still compresses nicely and is faster to write
VTP_THRESHOLD_DECIMALS = 5 
VTP_MAX_POLYS = 2*1000000       # 2 million polygons limit for an isocontour 3D surface. LZMA-compressed .vtp size
                                # depends on geometry: up to 110 MB for complex surfaces
VTP_MIN_POLYS_FOR_REDUCTION = 1000  # Minimum number of cells in sub-polygons to apply reduction (avoid costly decimation on tiny meshes)
VTP_POLYS_REDUCTION_THRESHOLD = 1.2 # If n. of polygons exceeds VTP_MAX_POLYS by 20% or less, we do not reduce (it is costly)
VTP_CHUNK_SIZE = 1024*1024*1024 # 1 GiB
VTP_CHUNK_COMPR_LEVEL = 2       # zlib compression: -1 = zlib default (6), 0 = no compression, 9 = max compression (slow)

# Apply transform to VTK images (VTI files)
TRANSFORM_VTI = True

# Apply transform to isocontours (VTP files)
TRANSFORM_VTP = True

# Take timings and memory usage
PROFILING = True  # If True, we will take timings and memory usage for each step and write them to the log file

# Print non-critical messages to terminal or not
VERBOSE_LEVEL = 0
