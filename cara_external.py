import os
import numpy as np
import pandas as pd
from PIL import Image


# ============================================================
# CONTEXT-AWARE ADAPTIVE RELIABILITY ASSESSMENT (CARA)
# External Dataset: CRC-VAL-HE-7K
# ============================================================


# ============================================================
# 1. PATHS
# ============================================================

CONFIDENCE_FILE = (
    "dataset/external/processed/"
    "external_confidence_results.csv"
)

IMAGE_DIR = (
    "dataset/external/CRC-VAL-HE-7K"
)

OUTPUT_FILE = (
    "dataset/external/processed/"
    "cara_external_results.csv"
)


# ============================================================
# 2. PARAMETERS
# ============================================================

# Conventional Softmax threshold
SOFTMAX_THRESHOLD = 0.80


# CARA factor weights
W_CONFIDENCE = 0.40
W_IMAGE_QUALITY = 0.20
W_CLASS_CONFIDENCE = 0.20
W_STABILITY = 0.20


# ============================================================
# 3. LOAD SOFTMAX RESULTS
# ============================================================

print("\n==========================================")
print("CARA - EXTERNAL DATASET")
print("==========================================")

data = pd.read_csv(
    CONFIDENCE_FILE
)

print(
    "\nTotal External Images:",
    len(data)
)

print(
    "Columns:",
    list(data.columns)
)


# ============================================================
# 4. IMAGE QUALITY FUNCTION
# ============================================================

def calculate_image_quality(image):

    image = np.asarray(
        image
    ).astype(
        np.float32
    )

    # Normalize pixel values
    if image.max() > 1:
        image = image / 255.0


    # --------------------------------------------------------
    # Brightness
    # --------------------------------------------------------

    brightness = np.mean(
        image
    )

    brightness_score = (
        1 -
        abs(
            brightness - 0.5
        ) / 0.5
    )

    brightness_score = np.clip(
        brightness_score,
        0,
        1
    )


    # --------------------------------------------------------
    # Contrast
    # --------------------------------------------------------

    contrast = np.std(
        image
    )

    contrast_score = np.clip(
        contrast / 0.25,
        0,
        1
    )


    # --------------------------------------------------------
    # Overall Image Quality
    # --------------------------------------------------------

    quality_score = (
        0.5 * brightness_score
        +
        0.5 * contrast_score
    )

    return quality_score


# ============================================================
# 5. CLASS-WISE CONFIDENCE
# ============================================================

class_confidence = (
    data
    .groupby(
        "Predicted_PanNuke_Label"
    )["Confidence"]
    .mean()
)

print(
    "\nClass-wise confidence calculated."
)


# ============================================================
# 6. ADD CLASS CONFIDENCE
# ============================================================

data["Class_Confidence"] = (
    data[
        "Predicted_PanNuke_Label"
    ]
    .map(
        class_confidence
    )
)


# ============================================================
# 7. NORMALIZE CLASS CONFIDENCE
# ============================================================

minimum_class_confidence = (
    data["Class_Confidence"].min()
)

maximum_class_confidence = (
    data["Class_Confidence"].max()
)


if (
    maximum_class_confidence
    !=
    minimum_class_confidence
):

    data[
        "Class_Confidence_Normalized"
    ] = (

        (
            data["Class_Confidence"]
            -
            minimum_class_confidence
        )
        /
        (
            maximum_class_confidence
            -
            minimum_class_confidence
        )
    )

else:

    data[
        "Class_Confidence_Normalized"
    ] = 1.0


# ============================================================
# 8. CONFIDENCE STABILITY
# ============================================================

data["Confidence_Std"] = (
    data["Confidence"]
    .rolling(
        window=10,
        min_periods=2
    )
    .std()
)

data["Confidence_Std"] = (
    data["Confidence_Std"]
    .fillna(0)
)


# Lower variation = higher stability

data["Stability_Score"] = (
    1 -
    np.clip(
        data["Confidence_Std"],
        0,
        1
    )
)


# ============================================================
# 9. IMAGE QUALITY ASSESSMENT
# ============================================================

quality_scores = []


for image_number in data["Image"]:

    image_number = int(
        image_number
    )

    found_image = None


    # Search through class folders
    for class_name in os.listdir(
        IMAGE_DIR
    ):

        class_folder = os.path.join(
            IMAGE_DIR,
            class_name
        )

        if not os.path.isdir(
            class_folder
        ):
            continue


        for extension in [
            ".jpg",
            ".jpeg",
            ".png",
            ".tif",
            ".tiff"
        ]:

            possible_path = os.path.join(
                class_folder,
                f"{image_number}{extension}"
            )

            if os.path.exists(
                possible_path
            ):

                found_image = possible_path
                break


        if found_image is not None:
            break


    # --------------------------------------------------------
    # Calculate Image Quality
    # --------------------------------------------------------

    if found_image is not None:

        try:

            image = Image.open(
                found_image
            ).convert(
                "RGB"
            )

            quality = (
                calculate_image_quality(
                    image
                )
            )

        except:

            quality = 0.5

    else:

        quality = 0.5


    quality_scores.append(
        quality
    )


data["Image_Quality"] = (
    quality_scores
)


# ============================================================
# 10. CARA RELIABILITY SCORE
# ============================================================

data[
    "CARA_Reliability_Score"
] = (

    W_CONFIDENCE *
    data["Confidence"]

    +

    W_IMAGE_QUALITY *
    data["Image_Quality"]

    +

    W_CLASS_CONFIDENCE *
    data[
        "Class_Confidence_Normalized"
    ]

    +

    W_STABILITY *
    data["Stability_Score"]
)


# ============================================================
# 11. ADAPTIVE THRESHOLD
# ============================================================

cara_mean = (
    data[
        "CARA_Reliability_Score"
    ].mean()
)

cara_std = (
    data[
        "CARA_Reliability_Score"
    ].std()
)


# Adaptive threshold
adaptive_threshold = (
    cara_mean -
    0.5 * cara_std
)


# Keep threshold in reasonable range
adaptive_threshold = np.clip(
    adaptive_threshold,
    0.60,
    0.90
)


# ============================================================
# 12. CARA RELIABILITY DECISION
# ============================================================

data["CARA_Status"] = np.where(

    data[
        "CARA_Reliability_Score"
    ]
    >=
    adaptive_threshold,

    "Reliable",

    "Unreliable"
)


# ============================================================
# 13. CONVENTIONAL SOFTMAX DECISION
# ============================================================

data["Softmax_Status"] = np.where(

    data["Confidence"]
    >=
    SOFTMAX_THRESHOLD,

    "Reliable",

    "Unreliable"
)


# ============================================================
# 14. SOFTMAX RESULTS
# ============================================================

softmax_reliable = (
    data["Softmax_Status"]
    == "Reliable"
).sum()

softmax_unreliable = (
    data["Softmax_Status"]
    == "Unreliable"
).sum()


softmax_reliable_percentage = (
    softmax_reliable
    /
    len(data)
) * 100

softmax_unreliable_percentage = (
    softmax_unreliable
    /
    len(data)
) * 100


# ============================================================
# 15. CARA RESULTS
# ============================================================

cara_reliable = (
    data["CARA_Status"]
    == "Reliable"
).sum()

cara_unreliable = (
    data["CARA_Status"]
    == "Unreliable"
).sum()


cara_reliable_percentage = (
    cara_reliable
    /
    len(data)
) * 100

cara_unreliable_percentage = (
    cara_unreliable
    /
    len(data)
) * 100


# ============================================================
# 16. PRINT SOFTMAX RESULTS
# ============================================================

print("\n")
print("==========================================")
print("CONVENTIONAL SOFTMAX RESULTS")
print("==========================================")

print(
    "Threshold:",
    SOFTMAX_THRESHOLD
)

print(
    "Average Confidence:",
    round(
        data["Confidence"].mean(),
        4
    )
)

print(
    "Reliable:",
    softmax_reliable
)

print(
    "Unreliable:",
    softmax_unreliable
)

print(
    "Reliable Percentage:",
    round(
        softmax_reliable_percentage,
        2
    ),
    "%"
)

print(
    "Unreliable Percentage:",
    round(
        softmax_unreliable_percentage,
        2
    ),
    "%"
)


# ============================================================
# 17. PRINT CARA RESULTS
# ============================================================

print("\n")
print("==========================================")
print("CARA RESULTS")
print("==========================================")

print(
    "Adaptive Threshold:",
    round(
        adaptive_threshold,
        4
    )
)

print(
    "Average CARA Reliability Score:",
    round(
        data[
            "CARA_Reliability_Score"
        ].mean(),
        4
    )
)

print(
    "Reliable:",
    cara_reliable
)

print(
    "Unreliable:",
    cara_unreliable
)

print(
    "Reliable Percentage:",
    round(
        cara_reliable_percentage,
        2
    ),
    "%"
)

print(
    "Unreliable Percentage:",
    round(
        cara_unreliable_percentage,
        2
    ),
    "%"
)


# ============================================================
# 18. SOFTMAX vs CARA
# ============================================================

print("\n")
print("==========================================")
print("SOFTMAX vs CARA")
print("==========================================")

print(
    "\n                    Softmax       CARA"
)

print(
    "Average Score       ",
    round(
        data["Confidence"].mean(),
        4
    ),
    "       ",
    round(
        data[
            "CARA_Reliability_Score"
        ].mean(),
        4
    )
)

print(
    "Reliable %          ",
    round(
        softmax_reliable_percentage,
        2
    ),
    "%       ",
    round(
        cara_reliable_percentage,
        2
    ),
    "%"
)

print(
    "Unreliable %        ",
    round(
        softmax_unreliable_percentage,
        2
    ),
    "%       ",
    round(
        cara_unreliable_percentage,
        2
    ),
    "%"
)


# ============================================================
# 19. SAVE RESULTS
# ============================================================

data.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n")
print(
    "CARA results saved successfully!"
)

print(
    OUTPUT_FILE
)