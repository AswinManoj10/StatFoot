import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
from sportsvision.cli import main
main()
