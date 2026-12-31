"""The 20 designs of pack 1 ("Neon Midnight"). One design = one scene concept, rendered NATIVELY
three times (phone / desktop / tablet) - three separate compositions, never one image cropped three ways.

Rules baked into every prompt: no character/franchise/artist/real-person tags; 'safe' rating tag;
mostly scenery and faceless figures (fewer anatomy failures, fewer NSFW drifts).
Tag order follows the model card: subject, rating, scene tags, quality tags last.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import config as C


@dataclass(frozen=True)
class Design:
    id: str
    slug: str
    title: str
    subject: str   # "none" = scenery (no figure required) | "figure" = one person MUST be detected
    tags: str


PACK_STYLE = "night, rain, wet reflections, neon cyan magenta, cinematic lighting, intricate detail, depth of field"
QUALITY = "year 2025, masterpiece, high score, absurdres"

FORMAT_TAGS = {
    "phone": "vertical composition, dark gradient sky, empty space in upper area",
    "desktop": "wide shot, panoramic",
    "tablet": "centered composition, symmetrical, balanced margins",
}

NEGATIVE = (
    "lowres, bad anatomy, bad hands, text, error, missing finger, extra digits, fewer digits, cropped, "
    "worst quality, low quality, low score, bad score, average score, signature, watermark, username, blurry, "
    "nsfw, explicit, sensitive, suggestive, nude, cleavage, underwear, child, young, logo, artist name, "
    "speech bubble, border, frame, multiple views, jpeg artifacts"
)

DESIGNS: List[Design] = [
    Design("nm01", "rooftop-rain", "Rooftop Rain", "none",
           "no humans, safe, rooftop, rain puddles, city skyline, tall skyscrapers, glowing light strips, pink and cyan lights"),
    Design("nm02", "ramen-alley", "Ramen Alley", "none",
           "no humans, safe, narrow alley, food stall, paper lanterns, steam, wet pavement, glowing light strips"),
    Design("nm03", "megacity-midnight", "Megacity Midnight", "none",
           "no humans, safe, megacity, towering skyscrapers, flying cars, aerial view, distant lights, fog"),
    Design("nm04", "monorail-bridge", "Monorail Bridge", "none",
           "no humans, safe, elevated monorail, bridge, train, city lights, bokeh"),
    Design("nm05", "clear-umbrella", "Clear Umbrella", "figure",
           "1other, solo, from behind, safe, transparent umbrella, hooded techwear raincoat, standing, rainy street"),
    Design("nm06", "edge-of-the-city", "Edge of the City", "figure",
           "1boy, male focus, adult, solo, from behind, safe, sitting on rooftop edge, looking at skyline, hoodie"),
    Design("nm07", "vending-glow", "Vending Glow", "none",
           "no humans, safe, vending machines, empty street, glowing windows, puddles"),
    Design("nm08", "rooftop-cat", "Rooftop Cat", "none",
           "no humans, safe, cat, sitting on railing, rooftop, city lights background, bokeh"),
    Design("nm09", "highway-light-trails", "Highway Light Trails", "none",
           "no humans, safe, elevated highway, light trails, long exposure, skyline, overpass"),
    Design("nm10", "tower-beams", "Tower Beams", "none",
           "no humans, safe, tall tower, light beams, holographic lights, clouds, skyscrapers"),
    Design("nm11", "window-seat", "Window Seat", "none",
           "no humans, safe, cozy apartment interior, large window, rain on glass, city view, desk lamp, plants, indoors"),
    Design("nm12", "canal-footbridge", "Canal Footbridge", "none",
           "no humans, safe, canal, footbridge, water reflections, mist, buildings, glowing lanterns"),
    Design("nm13", "hooded-watcher", "Hooded Watcher", "figure",
           "1other, solo, from behind, safe, long hooded cloak, standing on skyscraper edge, wind, looking at city"),
    Design("nm14", "parked-bike", "Parked Bike", "none",
           "no humans, safe, motorcycle, parked, wet street, glowing light strips, empty street"),
    Design("nm15", "empty-arcade", "Empty Arcade", "none",
           "no humans, safe, arcade, glowing cabinets, empty room, indoors, light strips, reflective floor"),
    Design("nm16", "stairs-of-light", "Stairs of Light", "none",
           "no humans, safe, long staircase, narrow alley, paper lanterns, glowing signs, steps, tall buildings"),
    Design("nm17", "last-train", "Last Train", "figure",
           "1girl, adult, solo, safe, sitting, train interior, window, looking outside, side view, jacket, city lights outside"),
    Design("nm18", "skybridge", "Skybridge", "figure",
           "1boy, male focus, adult, solo, safe, standing, skybridge, hands in pockets, wind, from side, jacket"),
    Design("nm19", "grid-from-above", "Grid From Above", "none",
           "no humans, safe, aerial view, city grid, dense lights, fog, rooftops, towers"),
    Design("nm20", "blossoms-and-neon", "Blossoms and Neon", "none",
           "no humans, safe, small park, cherry blossoms, trees, path, city skyline background, glowing lanterns"),
    Design("nm21", "neon-ronin", "Neon Ronin", "figure",
           "1boy, male focus, adult, solo, safe, original character, cyberpunk samurai, glowing katana, "
           "techwear haori, neon mask, standing in rain, dramatic rim light, from low angle"),
    Design("nm22", "holo-idol", "Holo Idol", "figure",
           "1girl, adult, solo, safe, original character, cyberpunk pop idol, holographic jacket, "
           "glowing headphones, neon stage lights, rain mist, confident pose, upper body"),
    Design("nm23", "chrome-courier", "Chrome Courier", "figure",
           "1other, solo, safe, original character, cyberpunk courier, reflective visor helmet, "
           "cropped techwear jacket, neon backpack, standing on skybridge, city lights bokeh"),
    Design("nm24", "midnight-mecha-pilot", "Midnight Mecha Pilot", "figure",
           "1girl, adult, solo, safe, original character, cyberpunk mecha pilot, flight suit, "
           "helmet under arm, standing before giant mecha hangar, neon warning lights, cinematic"),
]

BY_ID = {d.id: d for d in DESIGNS}


def build_prompt(design: Design, device: str) -> str:
    return ", ".join([design.tags, QUALITY, FORMAT_TAGS[device], PACK_STYLE])


def design_number(design: Design) -> str:
    return design.id.replace("nm", "")


def final_filename(design: Design, device: str) -> str:
    f = C.FORMATS[device]
    return f"{C.PACK_SLUG}_{design_number(design)}_{design.slug}_{device}_{f.final_w}x{f.final_h}.jpg"
