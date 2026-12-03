"""Install the GuideLLM 0.8.1 scheduler shutdown fixes in the active environment.

The patch combines upstream #1223, #1476 and #1543 while retaining the
release's asyncio.TimeoutError spelling for Python 3.10.
"""

from importlib.metadata import distribution
from pathlib import Path
import subprocess


def apply_backport(site_packages: Path) -> None:
    if distribution("guidellm").version != "0.8.1":
        raise RuntimeError("The scheduler backport requires GuideLLM 0.8.1")
    patch = Path(__file__).with_name("guidellm-0.8.1-worker-group.patch")
    command = ["git", "apply", "--whitespace=error"]
    patch_file = str(patch.resolve())
    already_applied = subprocess.run(
        [*command, "--check", "--reverse", patch_file],
        cwd=site_packages,
        capture_output=True,
        check=False,
    )
    if already_applied.returncode != 0:
        subprocess.run([*command, patch_file], cwd=site_packages, check=True)


if __name__ == "__main__":
    apply_backport(Path(distribution("guidellm").locate_file("")))
