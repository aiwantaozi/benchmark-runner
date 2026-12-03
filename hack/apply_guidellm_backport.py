"""Install the GuideLLM 0.8.1 scheduler shutdown fixes in the Runner image.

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
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(patch.resolve())],
        cwd=site_packages,
        check=True,
    )


if __name__ == "__main__":
    apply_backport(Path(distribution("guidellm").locate_file("")))
