# Robots in the gold set (Larg v Supernova), as seen in the top-down crops

Angles: 0 = right, 90 = up, counter-clockwise. `front_deg` is the direction from the robot's centre to its front.

## Larg (teal)

Shape: an isosceles triangle. The wide end is a black pod block with ribbed black wheels/treads on both sides; the narrow end is the apex of the teal V, where dark forks stick out a few cm beyond the teal.

- **Top (right way up):** an open teal V-shaped arm (two thin arms with a big opening between them) pivoting on a round dark hub near the wide end. A black cover across the wide end carries the "LARG" lettering (white, often rendering light blue). Good examples: #0460, #0109, #0239, #0368.
- **Underside (upside down):** a solid teal triangular plate with a few small holes and a small triangular/slot cut-out, no hub, no lettering; the wide end is plain black with visible screw dots and tread teeth. Good examples: #0251, #0146, #0136, #0255, #0044.
- **FRONT = the apex of the V (the fork end).** Back = the wide black wheel/label end. Same rule right way up and upside down: front_deg points from the wide end to the apex.
- Confidence in the front: high. The forks are visible beyond the apex in many crops (#0408, #0263, #0261, #0130), and the wheels are all at the other end.
- Confidence in top vs underside: high when the label or the solid plate is visible; "unsure" when blur hides both.

## Supernova (dark)

Shape: a roughly square dark box with four wheels at the corners.

- **FRONT = the weapon end:** a shiny grey cylinder (drum) lying across the body, flanked by purple parts, with a pale grey U-shaped guard frame/bar wrapped in front of it. The frame often shows as a light bar or light rectangle sticking out past the body (#0005, #0001, #0371, #0222, #0125). Back = the end covered by a flat panel, with the rear wheels poking out at the corners. Order from back to front on the top side: flat dark panel (has a small circle mark) -> two small white/silver motors -> purple parts -> drum -> pale frame.
- Confidence in the front: medium-high. The drum and the frame are always at the same end, and that is the only end with a weapon. If it turned out the team calls the other end the front, every Supernova front_deg would be off by exactly 180.
- **Side A, labelled upside_down = "no":** drum, motors and purple parts visible, wheels look dark (covered from above). Examples: #0039, #0123, #0326, #0005.
- **Side B, labelled upside_down = "yes":** a flat grey plate over most of the body with a small rectangular label/slot, all four wheels showing pale, pale frame at the front, no purple. Examples: #0437, #0427, #0453, #0415, #0495, and the long static run at the camera edge (#0515 and similar).
- Confidence in which side is the top: medium only. It rests on design reasoning (exposed internals and covered wheels on top, flat plate with bare wheels underneath), not on anything printed on the robot. If wrong, "yes" and "no" swap for Supernova but front_deg is unaffected. Blurred or dark crops are "unsure".
- A helper cue used on dark crops where neither drum nor frame was clear (#0461, #0439, #0417, #0429, #0445): the rear-right wheel sits splayed outward; those are conf "medium" at best.

## Conventions used in labels.jsonl

- `robot` is whatever is under the crop centre. When two robots touch at the centre and it could not be decided: "both" (3 crops). One crop is bare floor ("none").
- Larg edge-on (flipping, standing on its side) shows only a ribbed black strip plus a sliver of teal: front null, axis_deg given, airborne "yes".
- "airborne: yes" also covers a robot sitting on top of the other one, or clearly oversized/smeared.
- "airborne: unsure" is used for ghosted/blurred or stretched views where height could not be judged.
- Crops where the robot is mostly outside the camera view (black area) have front null or conf low/medium, with a note.
