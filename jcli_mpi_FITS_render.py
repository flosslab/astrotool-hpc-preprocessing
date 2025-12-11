# CLI for mpi_FITS_render.py, JSON-based

# Created 20250211-1 FC
# Last modified 20250303-1 FC

import argparse
import mpi_FITS_render


def parse_cli_args():
# Typical command line:
# mpiexec python3 jcli_mpi_FITS_render.py -j <ops_and_params.json>
    parser = argparse.ArgumentParser(description="Renders FITS datacube in parallel using MPI (splits along Y axis)")
    parser.add_argument('-j', '--input', type=str, required=True, help="Input JSON")
    args = parser.parse_args()
    return args.input.strip()


#
# MAIN
#

def main():
    input_JSON_filename = parse_cli_args()

    mpi_FITS_render.process_json(input_JSON_filename)


if __name__ == "__main__":
    main()