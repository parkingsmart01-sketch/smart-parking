
from pathlib import Path
import xml.etree.ElementTree as ET

BASE_DIR = Path(__file__).resolve().parent.parent

XML_PATH = (
    BASE_DIR / "database" / "PKLot" / "PKLot"
    / "PUCPR" / "Sunny" / "2012-09-11"
    / "2012-09-11_15_16_58.xml"
)

tree = ET.parse(XML_PATH)
root = tree.getroot()

print("Vérification des coordonnées des 5 premières places\n")

for space in root.findall("space")[:5]:

    space_id = space.get("id")
    occupied = space.get("occupied")

    contour = space.find("contour")

    if contour is None:
        print(f"Place {space_id} : aucun contour")
        continue

    points = []

    for point in contour.findall("point"):
        x = float(point.get("x"))
        y = float(point.get("y"))
        points.append((x, y))

    print(f"Place {space_id}")
    print(f"État : {'Occupée' if occupied == '1' else 'Libre'}")
    print(f"Coordonnées : {points}")
    print("-" * 40)
