import os
import re
import subprocess

import dagster as dg

WSL_PROJECT = (
    "/mnt/d/uir 5 eme annee/BIGDATA/projet/ecommerce-recommender"
)


@dg.asset(deps=["retailrocket_spark_silver"])
def retailrocket_hudi() -> dict:
    """Construit la table Hudi depuis le dernier run Spark."""

    command = (
        f"cd '{WSL_PROJECT}' && "
        ".venv_linux/bin/python "
        "ml/exploration/retailrocket_hudi_stage.py"
    )

    env = os.environ.copy()
    env["RETAILROCKET_RUN_ID"] = "20261230_102014"

    result = subprocess.run(
        ["wsl.exe", "bash", "-lc", command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3600,
        env=env,
    )

    if result.returncode != 0:
        raise dg.Failure(
            description="L'intégration Hudi a échoué.",
            metadata={
                "return_code": result.returncode,
                "stdout": dg.MetadataValue.text(result.stdout[-12000:]),
                "stderr": dg.MetadataValue.text(result.stderr[-12000:]),
            }
        )

    if "HUDI_RUSTFS_INTEGRATION_SUCCESS" not in result.stdout:
        raise dg.Failure("Le marqueur de succès Hudi est absent.")

    match = re.search(r"HUDI_COUNT:\s*(\d+)", result.stdout)

    return {
        "status": "success",
        "hudi_rows": int(match.group(1)) if match else 0,
        "output": result.stdout[-12000:],
    }
