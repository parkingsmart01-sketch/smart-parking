
from pathlib import Path
import cv2
import xml.etree.ElementTree as ET

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = (
    BASE_DIR / "database" / "PKLot" / "PKLot"
    / "PUCPR" / "Sunny" / "2012-09-11"
    / "2012-09-11_15_16_58.jpg"
)

XML_PATH = IMAGE_PATH.with_suffix(".xml")

# Charger l'image et le XML
image = cv2.imread(str(IMAGE_PATH))
tree = ET.parse(XML_PATH)
root = tree.getroot()

if image is None:
    raise FileNotFoundError("Image introuvable.")

occupied_count = 0
free_count = 0

# Parcourir toutes les places
for space in root.findall("space"):

    space_id = space.get("id")
    occupied = space.get("occupied")

    # Afficher l'identifiant et l'état
    if occupied == "1":
        status = "OCCUPEE"
        color = (0, 0, 255)
        occupied_count += 1
    else:
        status = "LIBRE"
        color = (0, 255, 0)
        free_count += 1

    # Afficher les coordonnées XML
    print(
        f"Place {space_id} : {status}"
    )

    # Dessiner le polygone si les coordonnées existent
    polygon = space.find("contour")

    if polygon is not None:
        points = []

        for point in polygon.findall("point"):
            x = int(float(point.get("x")))
            y = int(float(point.get("y")))
            points.append([x, y])

        if len(points) >= 3:
            points = __import__("numpy").array(points, dtype="int32")
            cv2.polylines(
                image, [points], True, color, 2
            )

# Afficher les statistiques
print("\n===== STATISTIQUES =====")
print("Places occupées :", occupied_count)
print("Places libres :", free_count)
print("Total :", occupied_count + free_count)

cv2.imshow("Detection des places - PKLot", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
