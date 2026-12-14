"""Fetch the Portuguese course CSV from its original UCI archive."""
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

SOURCE = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

def get_dataset():
    destination = Path(__file__).resolve().with_name("student-por.csv")
    if destination.exists():
        return destination
    with urlopen(SOURCE, timeout=45) as response:
        archive = ZipFile(BytesIO(response.read()))
    if "student.zip" in archive.namelist():
        archive = ZipFile(BytesIO(archive.read("student.zip")))
    member = next(name for name in archive.namelist() if Path(name).name == destination.name)
    content = archive.read(member)
    if len(content.splitlines()) != 650:
        raise ValueError("Unexpected UCI dataset row count")
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(destination)
    return destination

if __name__ == "__main__":
    print(get_dataset())
