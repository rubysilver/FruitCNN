import os
from PIL import Image
import glob


def process_images(folder_path, base_name="name"):
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist.")
        return

    image_extensions = [
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.bmp",
        "*.gif",
        "*.tiff",
        "*.webp",
    ]

    image_files = []
    for ext in image_extensions:
        pattern = os.path.join(folder_path, ext)
        image_files.extend(glob.glob(pattern, recursive=False))
        pattern = os.path.join(folder_path, ext.upper())
        image_files.extend(glob.glob(pattern, recursive=False))

    image_files = list(set(image_files))

    if not image_files:
        print(f"No image files found in '{folder_path}'")
        return

    print(f"Found {len(image_files)} image(s) to process.")

    image_files.sort()

    processed_count = 0
    files_to_delete = []

    for i, image_path in enumerate(image_files, 1):
        try:
            if not os.path.exists(image_path):
                continue

            new_filename = f"{base_name}-{processed_count + 1}.jpg"
            new_path = os.path.join(folder_path, new_filename)

            if os.path.exists(new_path) and os.path.samefile(image_path, new_path):
                print(f"Skipping {os.path.basename(image_path)} - already processed")
                processed_count += 1
                continue

            with Image.open(image_path) as img:
                if img.mode in ("RGBA", "LA", "P"):
                    rgb_img = Image.new("RGB", img.size, (255, 255, 255))
                    if img.mode == "P":
                        img = img.convert("RGBA")
                    rgb_img.paste(
                        img,
                        mask=img.split()[-1] if img.mode in ("RGBA", "LA") else None,
                    )
                    img = rgb_img
                elif img.mode != "RGB":
                    img = img.convert("RGB")

                counter = 1
                while os.path.exists(new_path):
                    new_filename = f"{base_name}-{processed_count + 1}_{counter}.jpg"
                    new_path = os.path.join(folder_path, new_filename)
                    counter += 1

                img.save(new_path, "JPEG", quality=95, optimize=True)

                if not os.path.samefile(image_path, new_path):
                    files_to_delete.append(image_path)

                processed_count += 1
                print(f"Processed: {os.path.basename(image_path)} -> {new_filename}")

        except Exception as e:
            print(f"Error processing {os.path.basename(image_path)}: {str(e)}")

    for file_path in files_to_delete:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception as e:
            print(f"Warning: Could not delete {os.path.basename(file_path)}: {str(e)}")

    print(f"\nProcessing complete! {processed_count} images processed successfully.")


folder_path = (
    "C:/Users/Miljenko Krželj/Downloads/fruit360_clean_project/custom_images/Tomato 7"
)
base_name = "tomato"

process_images(folder_path, base_name)
