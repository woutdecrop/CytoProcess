import os
import pandas as pd
from skimage.io import imread
from skimage import measure, morphology
from skimage.color import rgb2gray
import numpy as np
from tqdm import tqdm


import os

os.environ["SPOTLIGHT_ACCEPT_TERMS_AND_CONDITIONS"] = "true"
os.environ["SPOTLIGHT_LICENSE_PATH"] = r"\\qarchive\data_sensors\plankton-imager-10\not_processed\spotlight\clea-parcerisas.key"

print("License path:", os.environ.get("SPOTLIGHT_LICENSE_PATH"))
print("License exists:", os.path.isfile(os.environ["SPOTLIGHT_LICENSE_PATH"]))

from renumics import spotlight

# ---------- FUNCTIONS ----------

def getImageRegionList(filename):
    """Return region properties of thresholded image."""
    image = imread(filename)

    if image.ndim == 3:
        image = rgb2gray(image)

    # Threshold image (simple mean threshold)
    image_threshold = np.where(image > np.mean(image), 0., 1.0)

    # Dilation
    image_dilated = morphology.dilation(image_threshold, np.ones((4, 4)))

    # Label connected regions
    label_list = measure.label(image_dilated)

    # Combine with thresholded image
    label_list = (image_threshold * label_list).astype(int)

    return measure.regionprops(label_list)


def getMaxArea(filename):
    """Return the region with the largest area."""
    region_list = getImageRegionList(filename)
    maxArea = None
    for prop in region_list:
        if maxArea is None or prop.area > maxArea.area:
            maxArea = prop
    return maxArea


def getMaxAreaDict(filename):
    """Return dictionary of features for the largest object in an image."""
    prop = getMaxArea(filename)

    if prop is None:
        return {'area': 0}

    return {
        'object_additional_diameter_equivalent': prop.equivalent_diameter_area,
        'object_additional_length_minor_axis': prop.axis_minor_length,
        'object_additional_length_major_axis': prop.axis_major_length,
        'object_additional_eccentricity': prop.eccentricity,
        'object_additional_area': prop.area,
        'object_additional_perimeter': prop.perimeter,
        'object_additional_orientation': prop.orientation,
        'object_additional_area_convex': prop.area_convex,
        'object_additional_area_filled': prop.area_filled,
        'object_additional_box_min_row': prop.bbox[0],
        'object_additional_box_max_row': prop.bbox[2],
        'object_additional_box_min_col': prop.bbox[1],
        'object_additional_box_max_col': prop.bbox[3],
        'object_additional_ratio_extent': prop.extent,
        'object_additional_ratio_solidity': prop.solidity,
        'object_additional_inertia_tensor_eigenvalue1':
            prop.inertia_tensor_eigvals[0],
        'object_additional_inertia_tensor_eigenvalue2':
            prop.inertia_tensor_eigvals[1],
        'object_additional_moments_hu1': prop.moments_hu[0],
        'object_additional_moments_hu2': prop.moments_hu[1],
        'object_additional_moments_hu3': prop.moments_hu[2],
        'object_additional_moments_hu4': prop.moments_hu[3],
        'object_additional_moments_hu5': prop.moments_hu[4],
        'object_additional_moments_hu6': prop.moments_hu[5],
        'object_additional_moments_hu7': prop.moments_hu[6],
        'object_additional_euler_number': prop.euler_number,
        'object_additional_countcoords': len(prop.coords)
    }


# ---------- MAIN SCRIPT ----------

# Input folder with .tiff images
image_folder = rf"\\qarchive\data_sensors\plankton-imager-10\not_processed\spotlight"

# Output CSV file
csv_folder = rf"\\qarchive\data_sensors\plankton-imager-10\not_processed\spotlight"
os.makedirs(csv_folder, exist_ok=True)
output_csv = os.path.join(csv_folder, "image_metrics.csv")


# ---------- SPOTLIGHT VISUALIZATION ----------
from renumics import spotlight

# Find TIFF images recursively
tif_files = []

for root, dirs, files in os.walk(image_folder):
    for filename in files:
        if filename.lower().endswith((".tif", ".tiff")):
            tif_files.append(os.path.join(root, filename))

print(f"Found {len(tif_files)} TIFF images.")

image_properties = []

# Process all images
for file_path in tqdm(
    tif_files,
    desc="Processing images",
    unit="image"
):
    try:
        props = getMaxAreaDict(file_path)

        filename = os.path.basename(file_path)
        subfolder = os.path.basename(os.path.dirname(file_path))

        image_properties.append({
            "subfolder": subfolder,
            "image_name": filename,
            "image_path": file_path,
            **props
        })

    except Exception as error:
        print(f"\nCould not process {file_path}: {error}")

# Create the DataFrame after all images have been processed
df = pd.DataFrame(image_properties)

# Save the calculated metrics
df.to_csv(output_csv, index=False)
print(f"Saved {len(df)} rows to {output_csv}")



# Create embeddings
embedding_columns = [
    col for col in df.columns
    if col.startswith("object_additional")
]

df[embedding_columns] = (
    df[embedding_columns]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

df["embeddings"] = df[embedding_columns].values.tolist()


# ---------------------------------
# ANNOTATION COLUMNS
# ---------------------------------

# Add these columns only when they do not already exist
if "taxon_name" not in df.columns:
    df["taxon_name"] = "unlabeled"

if "review_status" not in df.columns:
    df["review_status"] = "unreviewed"

if "annotation_notes" not in df.columns:
    df["annotation_notes"] = ""


# Names you want to choose from
taxon_names = [
    "unlabeled",
    "appendicularia",
    "cnidaria",
    "copepoda",
    "chaetognatha",
    "other",
    "uncertain"
]

taxon_mapping = {
    name: number
    for number, name in enumerate(taxon_names)
}

status_mapping = {
    "unreviewed": 0,
    "confirmed": 1,
    "uncertain": 2,
    "reject": 3
}


# Tell Spotlight how to display each column
dtype = {
    "image_path": spotlight.Image,
    "embeddings": spotlight.Embedding,

    "taxon_name": spotlight.dtypes.CategoryDType(
        categories=taxon_mapping
    ),

    "review_status": spotlight.dtypes.CategoryDType(
        categories=status_mapping
    )
}


# ---------------------------------
# OPEN SPOTLIGHT
# ---------------------------------

viewer = spotlight.show(
    df,
    dtype=dtype,
    wait=True
)


# ---------------------------------
# SAVE EDITED ANNOTATIONS
# ---------------------------------

edited_df = viewer.df.copy()

# The embedding can always be reconstructed from the metric columns
edited_df = edited_df.drop(
    columns=["embeddings"],
    errors="ignore"
)

annotated_csv = os.path.join(
    csv_folder,
    "image_metrics_annotated.csv"
)

edited_df.to_csv(
    annotated_csv,
    index=False
)

print(f"Saved annotations to: {annotated_csv}")