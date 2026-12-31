import re
import subprocess

import dagster as dg


WSL_PROJECT = (
    "/mnt/d/uir 5 eme annee/BIGDATA/projet/ecommerce-recommender"
)


@dg.asset(deps=["source_data_status"])
def retailrocket_spark_silver() -> dict:
    """Exécute le preprocessing Spark et stocke les données dans RustFS."""

    command = (
        f"cd '{WSL_PROJECT}' && "
        ".venv_linux/bin/python "
        "ml/exploration/retailrocket_spark_local_to_rustfs.py"
    )

    result = subprocess.run(
        ["wsl.exe", "bash", "-lc", command],
        capture_output=True,
        text=True,
        timeout=3600,
    )

    if result.returncode != 0:
        raise dg.Failure(
            description="Le traitement Spark a échoué.",
            metadata={
                "stdout": dg.MetadataValue.md(result.stdout[-12000:]),
                "stderr": dg.MetadataValue.md(result.stderr[-12000:]),
            },
        )

    output = result.stdout
    match = re.search(r"RUN_ID:\s*(\S+)", output)

    return {
        "status": "success",
        "run_id": match.group(1) if match else "see_logs",
        "output": output[-12000:],
    }
