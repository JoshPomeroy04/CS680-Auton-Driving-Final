"""Compare CODA ground truth with four Florence-2 settings using saved predictions."""

from rare_hazards.models import FLORENCE_GROUNDING_MODEL, FLORENCE_OPEN_VOCAB_MODEL
from visualize_coda import main


FLORENCE_TITLES = {
    "florence2_base": "Florence-2 Base (Object Detection)",
    "florence2_base_ft": "Florence-2 Base FT (Object Detection)",
    FLORENCE_GROUNDING_MODEL: "Florence-2 Base FT (Phrase Grounding)",
    FLORENCE_OPEN_VOCAB_MODEL: "Florence-2 Base FT (Open Vocabulary Detection)",
}


if __name__ == "__main__":
    main(titles=FLORENCE_TITLES, output_prefix="visualizations_florence", description=__doc__)
