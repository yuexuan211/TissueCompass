#!/usr/bin/env python
import subprocess
import sys


def main():

    if len(sys.argv) < 2:
        raise ValueError("Usage: python run_pipeline.py <GSM_JOB_INDEX>")

    job_idx = sys.argv[1]
    scripts = [
        "0_image_preprocess/001_tile_image.py",
        "0_image_preprocess/002_seg.py",
        "0_image_preprocess/003_extract_boundary.py",
        "0_image_preprocess/004_stitch_image.py",
        "1_transcript_assign/001_assign.py",
        "1_transcript_assign/002_merge.py",
        "2_model_input/001_filter_leading_edge.py",
        "2_model_input/002_select_cyto_transcripts.py",
        "3_direction/001_direction.py",
    ]

    for script in scripts:

        result = subprocess.run(
            [
                sys.executable,
                script,
                job_idx,
            ],
            check=False,
        )

        if result.returncode != 0:

            print(f"\n❌ FAILED: {script}")

            sys.exit(result.returncode)

if __name__ == "__main__":
    main()
