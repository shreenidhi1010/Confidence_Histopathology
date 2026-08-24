import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# ============================================================
# PATHS
# ============================================================

IMAGE_DIR = "dataset/external/CRC-VAL-HE-7K"

RESULT_FILE = (
    "dataset/external/processed/"
    "cara_external_results.csv"
)

OUTPUT_DIR = (
    "dataset/external/processed/"
    "sample_predictions"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD RESULTS
# ============================================================

df = pd.read_csv(
    RESULT_FILE
)

print("\n==========================================")
print("SAMPLE CARA PREDICTION VISUALIZATION")
print("==========================================")

print(
    "Total Results:",
    len(df)
)


# ============================================================
# GET ALL ACTUAL IMAGE FILES
# ============================================================

image_files = []

valid_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff"
)

for root, dirs, files in os.walk(
    IMAGE_DIR
):

    for file in files:

        if file.lower().endswith(
            valid_extensions
        ):

            full_path = os.path.join(
                root,
                file
            )

            image_files.append(
                full_path
            )


# Sort to keep a consistent order
image_files.sort()


print(
    "Actual Images Found:",
    len(image_files)
)


# ============================================================
# CHECK DATASET / CSV SIZE
# ============================================================

if len(image_files) < len(df):

    print("\nWARNING:")
    print(
        "Number of images is smaller than "
        "number of CSV records."
    )

    print(
        "CSV records:",
        len(df)
    )

    print(
        "Images:",
        len(image_files)
    )


# ============================================================
# SELECT THREE CASES
# ============================================================

# LOW CONFIDENCE
low_index = (
    df["Confidence"]
    .idxmin()
)


# MEDIUM CONFIDENCE
medium_index = (
    (df["Confidence"] - 0.60)
    .abs()
    .idxmin()
)


# HIGH CONFIDENCE
high_index = (
    df["Confidence"]
    .idxmax()
)


selected_indices = [
    low_index,
    medium_index,
    high_index
]


# ============================================================
# CREATE VISUALIZATIONS
# ============================================================

for sample_number, csv_index in enumerate(
    selected_indices,
    start=1
):

    row = df.loc[
        csv_index
    ]


    # --------------------------------------------------------
    # Convert CSV index to image position
    # --------------------------------------------------------

    image_position = int(
        row["Image"]
    ) - 1


    if image_position < 0:

        print(
            "\nInvalid image position:",
            image_position
        )

        continue


    if image_position >= len(
        image_files
    ):

        print(
            "\nImage position outside dataset:",
            image_position
        )

        continue


    image_path = image_files[
        image_position
    ]


    # --------------------------------------------------------
    # Read result information
    # --------------------------------------------------------

    external_label = row[
        "External_Label"
    ]

    predicted_label = int(
        row[
            "Predicted_PanNuke_Label"
        ]
    )

    softmax_confidence = row[
        "Confidence"
    ]

    class_confidence = row[
        "Class_Confidence"
    ]

    image_quality = row[
        "Image_Quality"
    ]

    stability = row[
        "Stability_Score"
    ]

    cara_score = row[
        "CARA_Reliability_Score"
    ]

    softmax_status = row[
        "Softmax_Status"
    ]

    cara_status = row[
        "CARA_Status"
    ]


    # --------------------------------------------------------
    # Print information
    # --------------------------------------------------------

    print("\n------------------------------------------")

    print(
        "Sample:",
        sample_number
    )

    print(
        "CSV Image ID:",
        int(row["Image"])
    )

    print(
        "Actual Image:",
        image_path
    )

    print(
        "External Class:",
        external_label
    )

    print(
        "PanNuke Prediction:",
        predicted_label
    )

    print(
        "Softmax Confidence:",
        round(
            softmax_confidence,
            4
        )
    )

    print(
        "CARA Score:",
        round(
            cara_score,
            4
        )
    )

    print(
        "Softmax Status:",
        softmax_status
    )

    print(
        "CARA Status:",
        cara_status
    )


    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    image = Image.open(
        image_path
    ).convert(
        "RGB"
    )


    # --------------------------------------------------------
    # Create figure
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 9)
    )


    plt.imshow(
        image
    )

    plt.axis(
        "off"
    )


    plt.title(
        "External Histopathology Image",
        fontsize=17
    )


    # --------------------------------------------------------
    # Display CARA information
    # --------------------------------------------------------

    information = (

        f"External Class        : "
        f"{external_label}\n"

        f"PanNuke Prediction    : "
        f"Class {predicted_label}\n\n"

        f"Softmax Confidence    : "
        f"{softmax_confidence:.4f}\n"

        f"Softmax Status        : "
        f"{softmax_status}\n\n"

        f"Class Confidence      : "
        f"{class_confidence:.4f}\n"

        f"Image Quality         : "
        f"{image_quality:.4f}\n"

        f"Confidence Stability  : "
        f"{stability:.4f}\n\n"

        f"CARA Reliability     : "
        f"{cara_score:.4f}\n"

        f"CARA Status           : "
        f"{cara_status}"
    )


    plt.figtext(
        0.05,
        0.02,
        information,
        fontsize=12,
        verticalalignment="bottom"
    )


    plt.tight_layout(
        rect=[
            0,
            0.27,
            1,
            1
        ]
    )


    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    output_file = os.path.join(
        OUTPUT_DIR,
        f"sample_prediction_{sample_number}.png"
    )


    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )


    plt.close()


    print(
        "Saved:",
        output_file
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n==========================================")
print("VISUALIZATION COMPLETE")
print("==========================================")

print(
    "\nOutput folder:"
)

print(
    OUTPUT_DIR
)