SCENE_PROMPTS = {
    "airport": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible, standing and walking through a modern airport terminal, rolling suitcase, full-body vertical composition, sharp facial detail, realistic textures and lighting",
    "railway_station": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible, waiting at a railway station platform, clear feet and shoes visible, documentary style realism, full-body vertical framing",
    "bus_stand": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible at an urban bus stand, natural standing pose, detailed clothing and shoes, realistic commuters in background, full-body vertical composition",
    "cafeteria": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible in a cafeteria beside table, natural seated-to-standing posture, full-body vertical framing, lifelike face and hair details",
    "office": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible in a modern office, natural working pose near desk, full-body vertical composition, highly detailed realism",
    "street": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible walking on a city street, dynamic stride, shoes visible, full-body vertical composition, true-to-life colors",
    "shopping_mall": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible in a shopping mall, casual standing pose near storefronts, realistic reflections and lighting, full-body vertical framing",
    "park": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible on a park pathway, natural walking pose, detailed face and clothes, full-body vertical composition",
    "gym": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible in a gym, athletic pose near equipment, realistic skin texture, full-body vertical framing",
    "restaurant": "ultra realistic full-body photo of the same man from head to toe, entire body fully visible in a restaurant setting, natural pose with dining table context, full-body vertical composition, highly detailed identity",
}


NEGATIVE_PROMPT = (
    "cartoon, painting, cgi, 3d render, lowres, blurry, distorted face, deformed body, "
    "extra fingers, duplicate person, identity drift, oversaturated, unrealistic skin, watermark, text, "
    "cropped head, cropped feet, cut off legs, cut off body, close-up portrait, half body"
)


def build_single_scene_prompt(scene_hint: str) -> str:
    return (
        f"ultra realistic full-body photo of the same person from the selfie, head to toe fully visible, "
        f"standing naturally in this {scene_hint} scene, preserve real-world colors, "
        f"accurate lighting and shadows, photorealistic skin texture, complete body visible including shoes, "
        f"background should match the original scene environment"
    )
