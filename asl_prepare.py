# Group A09
# Student IDs: 100539397, 100523557, 100534304, 100538247
# Task 4: prepare the group photos in the required size and naming format.
from pathlib import Path
from PIL import Image, ImageOps
import shutil
import csv

# Map each member's original image folder to their student ID for the output filename.
students = {
    "ASL Ammar": "100523557",
    "ASL Jacob/ASL": "100538247",
    "ASL James/asl_images_padded": "100534304",
    "ASL Maher": "100539397"
}


def save_image(source, destination):
    """Save a square 256x256 JPEG, leaving the source file untouched."""
    with Image.open(source) as original:
        # If a photo is already a correctly oriented 256x256 JPEG, copy it as it is.
        # This avoids resizing or compressing the same image again.
        if (original.format == "JPEG" and original.size == (256, 256)
                and original.getexif().get(274, 1) == 1):
            shutil.copy2(source, destination)
            return

        # Some phones store orientation in the EXIF metadata. Apply it first,
        # then convert to RGB so the output format is consistent.
        image = ImageOps.exif_transpose(original).convert("RGB")
        width, height = image.size

        # Use the shorter side to calculate the largest centre square without stretching the image.
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        image = image.crop((left, top, left + side, top + side))

        # Resize the square to 256x256. LANCZOS is the resampling filter and the JPEG settings keep quality high.
        image = image.resize((256, 256), Image.Resampling.LANCZOS)
        image.save(destination, "JPEG", quality=98, subsampling=0)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    output = root / "ASL_simple_output"

    # I keep the original photos and any previous prepared dataset unchanged.
    if output.exists():
        raise SystemExit("ASL_simple_output already exists. Rename the folder and try again.")
    output.mkdir()

    # Keep a log so we can trace each prepared photo back to the original and spot failures.
    with (output / "file_log.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(["original", "output", "result"])

        # Process one member at a time and skip any source folders that are missing.
        for folder_name, student_id in students.items():
            person = root / folder_name
            if not person.is_dir():
                print("Could not find folder:", person)
                continue

            for folder in sorted(person.iterdir()):
                if not folder.is_dir():
                    continue

                # Different group members used different folder names, so standardise them to A-Z.
                name = folder.name.upper().replace("ASL_", "").replace("ASL.", "")
                letter = name.split()[0]
                if len(letter) != 1 or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                    continue

                # Put all members' examples of the same letter into one output folder.
                letter_output = output / letter
                letter_output.mkdir(exist_ok=True)
                count = 0

                # Skip hidden files and anything that is not a supported image format.
                for photo in sorted(folder.iterdir()):
                    if (not photo.is_file() or photo.name.startswith(".")
                            or photo.suffix.lower() not in (".jpg", ".jpeg", ".png")):
                        continue

                    # The brief requires student ID, letter and example number in the filename.
                    destination = letter_output / f"{student_id}_{letter}_{count + 1}.jpg"
                    try:
                        save_image(photo, destination)
                        count += 1
                        writer.writerow([photo, destination, "Saved; needs visual check"])
                    # If a photo cannot be processed, record the problem and continue with the others.
                    except (OSError, ValueError) as error:
                        writer.writerow([photo, "", str(error)])
                        print("Could not save image:", photo, error)

                # Each person should have 10 examples per letter, so print the actual count for checking.
                print(student_id, letter, count, "images saved (should be 10)")

    print("Done, check the cropped photos in:", output)
