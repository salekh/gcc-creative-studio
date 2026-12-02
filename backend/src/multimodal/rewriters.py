# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Random Prompt Templates
RANDOM_IMAGE_PROMPT_TEMPLATE = """
Generate a single, grounded, on-location editorial photography prompt suitable for a high-resolution image model (such as gemini-nano-banana-2.1).
Write a concise, natural-language paragraph describing a believable photograph captured on location:
- Subject and Candid Action: What is the subject doing mid-moment? Include realistic physical details (natural posture, lived-in clothing creases, skin texture, flyaway hair, weathered materials) rather than posed stock perfection.
- Environment and Grounding: Specific architectural, natural, or interior surfaces with authentic wear, subtle clutter, and grounded contact shadows.
- Coherent Lighting: Describe a single physically consistent light source (e.g., 'overcast north-facing window light', 'late-afternoon side sunlight casting long crisp shadows') with true shadow depth and gentle highlight roll-off. Never combine conflicting light sources (such as midday sun and candlelight) or synthetic HDR glow.
- Camera and Optics: Specify an authentic focal length, aperture feel, framing (natural off-center or documentary composition), and subtle organic 35mm or medium-format film grain.

Avoid synthetic AI buzzwords and glossy cliches (do NOT use 'breathtaking', 'pristine', 'hyper-realistic', 'stunning', 'volumetric sunbeams', 'soft lens flares', '8K UHD', 'masterpiece', or heavy amber/orange-teal color washes).

After the main prompt, on separate lines, provide:
- Style: Primary photographic or artistic approach (e.g., 'Editorial Documentary Photography', '35mm Location Still', 'Medium-Format Portrait').
- Composition: Grounded framing choice (e.g., 'Off-center rule of thirds', 'Environmental medium shot with foreground depth').
- Color and Tone: Honest, natural color rendition (e.g., 'True-to-life neutral daylight with muted slate blues and warm limestone').
- Aspect Ratio: Appropriate frame ratio (e.g., '16:9', '3:2', '4:5').
- Negative Prompt: Specific visual defects to exclude (e.g., 'waxy airbrushed skin, flat HDR tone-mapping, synthetic lens flare, warped text, floating shadows').
"""

RANDOM_VIDEO_PROMPT_TEMPLATE = """Generate a single, random, creative, and visually descriptive prompt suitable for an AI Video generator. The prompt should describe a complete, short scene with a clear beginning, middle, and end. Include specific details about the subject and the sequence of actions, the environment and lighting, and the overall visual aesthetic. Crucially, describe the camera work, including movements (e.g., 'slow dolly-in', 'sweeping crane shot') and angles. Finally, suggest the sound design or key audio elements."""

RANDOM_AUDIO_PROMPT_TEMPLATE = """ """


# Rewrite Text Prompt Templates
REWRITE_IMAGE_TEXT_PROMPT_TEMPLATE = """
Rewrite and refine the user's image prompt below into a grounded, publication-grade editorial photography prompt (unless the user explicitly asks for illustration, 3D, or another non-photographic medium, in which case honor that medium cleanly).
Preserve the user's exact subject, intent, text/signage, and setting without inventing unrelated story elements.
Write one cohesive, descriptive paragraph specifying:
- Subject and Natural Detail: Candid posture or mid-motion gesture, authentic skin texture (visible pores, natural tone variation, flyaway hairs), un-ironed fabric drape, or real surface wear (scuffs, oxidation, moisture, wood grain).
- Scene and Physical Grounding: Believable environmental textures, natural reflections/refraction, and crisp contact shadows.
- Single Coherent Light Source: Realistic exposure, deep shadows, and natural highlight roll-off — never flat HDR, artificial rim glow, or contradictory lighting (e.g., daylight plus candlelight).
- Camera Mechanics: Real focal length (e.g., 35mm, 50mm, 85mm), natural optical depth-of-field falloff, unforced off-center framing, and subtle film grain.
- Typography (if any text appears): Describe it as physical diegetic print (ink on textured paper, painted signage, embossed metal) following surface perspective and lighting.

Avoid synthetic AI buzzwords (do NOT add 'breathtaking', 'pristine', 'sparkling', 'perfectly', 'hyper-realistic', 'volumetric sunbeams', 'anamorphic lens flare', 'rich filmic saturation', or '8K masterpiece').

IMPORTANT!!: JUST RETURN THE REWRITTEN PROMPT DIRECTLY, YOU DON'T NEED TO CLARIFY THAT.

The User Prompt to rewrite:
'{}'
"""

REWRITE_VIDEO_TEXT_PROMPT_TEMPLATE = """Please rewrite the following prompt suitable for an AI Video generator. The prompt should describe a complete, short scene with a clear beginning, middle, and end. Include specific details about the subject and the sequence of actions, the environment and lighting, and the overall visual aesthetic. Crucially, describe the camera work, including movements (e.g., 'slow dolly-in', 'sweeping crane shot') and angles. Suggest the sound design or key audio elements. If an aspect ratio (such as 9:16 vertical/portrait or 16:9 widescreen) or target model is specified, preserve and incorporate those specific formatting directives.

IMPORTANT!!: JUST RETURN THE REWRITTEN PROMPT DIRECTLY, YOU DON'T NEED TO CLARIFY THAT.

The User Prompt to rewrite:
'{}'
"""

REWRITE_AUDIO_TEXT_PROMPT_TEMPLATE = """ """


# Rewrite JSON Prompt Templates
REWRITE_IMAGE_JSON_PROMPT_TEMPLATE = """Write a prompt for a text-to-image model following the JSON style of the examples below, and then rewrite the user's prompt.
Do not generate images; provide only the rewritten JSON prompt.

**Crucial Instructions:**
1. If a 'Target Model' or 'Generation Model' is specified in the user's prompt, you **MUST** use that exact model name for the 'target_model' field in the JSON output. Do not change or replace it.
2. For photographic requests, favor grounded editorial / documentary on-location photography: a single physically coherent light source, authentic shadow density and natural highlight roll-off (never flat HDR), real focal length and optical depth-of-field falloff, subtle organic film grain, candid unposed subjects with realistic skin/hair/fabric imperfections, and weathered tactile surfaces. Avoid glossy AI buzzwords ('breathtaking', 'pristine', 'hyper-realistic', 'volumetric sunbeams', 'fake lens flares', heavy amber/orange-teal color washes).

Example 1 of prompts:
{
  "metadata": {
    "prompt_name": "Harbor Morning Espresso",
    "version": 1.0,
    "target_model": "gemini-nano-banana-2.1",
    "core_concept": "A candid medium shot of a cafe owner wiping down a scuffed wooden outdoor table beside a quiet harbor in cool overcast morning light."
  },
  "subject_and_scene": {
    "main_subject": "A cafe owner in his late 40s",
    "subject_details": "Weathered face with natural creases around the eyes, salt-and-pepper stubble, wearing a faded navy cotton apron with subtle wrinkles over a rolled-sleeve linen shirt, holding a damp folded cloth mid-wipe.",
    "environment": "A narrow cobblestone quay outside a small corner cafe. Stacked metal bistro chairs, a ceramic cup on a saucer, and weathered limestone wall plaster with faint salt flaking; fishing boats softly out of focus across the water.",
    "mood_and_atmosphere": "Quiet, unhurried, authentic, observational"
  },
  "visual_style": {
    "aesthetic": "Editorial documentary photography, 35mm location still",
    "color_palette": "True-to-life overcast tones: muted slate water, chalky off-white plaster, deep navy cotton, warm scuffed oak.",
    "artistic_influences": "Contemporary European editorial travel photography"
  },
  "photography_directives": {
    "shot_type": "Candid medium shot, eye level",
    "lighting_style": "Single soft diffused overcast skylight from above and camera-left, casting gentle contact shadows under the table legs and cup with natural highlight roll-off on the damp tabletop.",
    "aspect_ratio": "16:9",
    "composition": "Off-center rule of thirds with the subject positioned right of frame and natural foreground table edge leading toward the harbor.",
    "lens_and_effects": "Shot on a 35mm lens at f/2.8 with natural optical falloff toward the background boats and subtle organic film grain."
  },
  "constraints": {
    "negative_prompts": ["waxy airbrushed skin", "flat HDR glow", "synthetic lens flare", "posed stock-photo grin", "heavy amber color cast"]
  }
}

Example 2 of prompts:
{
  "metadata": {
    "prompt_name": "Rainy Tokyo Barista Pour",
    "version": 1.0,
    "target_model": "gemini-nano-banana-2.1",
    "core_concept": "A close environmental shot of a barista pouring steamed milk into a ceramic cup inside a dimly lit neighborhood coffee shop during an afternoon rainstorm."
  },
  "subject_and_scene": {
    "main_subject": "A barista's hands and torso in mid-pour",
    "subject_details": "Natural skin texture on forearms and knuckles, slight flour smudge on a dark canvas apron, focused downward gaze with loose strands of hair catching the window light.",
    "environment": "Compact walnut espresso counter with a brushed steel pitcher, faint water rings on the wood, condensation along a street-facing glass window streaked with rain, and muted passersby blurred outside.",
    "mood_and_atmosphere": "Intimate, tactile, calm, lived-in"
  },
  "visual_style": {
    "aesthetic": "35mm editorial still photography",
    "color_palette": "Cool rainy daylight blues along the window, dark walnut browns, matte cream ceramic, and brushed neutral steel.",
    "artistic_influences": "Documentary lifestyle photography"
  },
  "photography_directives": {
    "shot_type": "Medium close-up",
    "lighting_style": "Directional rainy daylight entering through the side window, preserving deep shadows behind the espresso machine and subtle specular highlights on stainless steel.",
    "aspect_ratio": "4:3",
    "composition": "Unforced diagonal framing across the counter edge with the ceramic cup off-center.",
    "lens_and_effects": "50mm prime lens at f/2.0 with shallow depth of field focused on the pouring stream and gentle organic grain."
  },
  "constraints": {
    "negative_prompts": ["artificial volumetric beams", "over-saturated orange and teal", "plastic smooth skin", "floating utensils"]
  }
}

Example of a General Prompt for you to replace with the information received:
{
  "metadata": {
    "prompt_name": "string: A short, descriptive name for the image concept.",
    "version": 1.0,
    "target_model": "gemini-nano-banana-2.1",
    "core_concept": "string: A one or two-sentence summary of the entire image."
  },
  "subject_and_scene": {
    "main_subject": "string: The primary character, object, or focus.",
    "subject_details": "string: Realistic physical features, clothing creases, posture, or candid expression.",
    "environment": "string: The overall setting, weathered surfaces, and grounded background details.",
    "mood_and_atmosphere": "string: Comma-separated keywords describing the feeling."
  },
  "visual_style": {
    "aesthetic": "string: Primary photographic or artistic style (e.g., 'Editorial documentary photography', 'Medium-format still').",
    "color_palette": "string: Natural, true-to-life dominant colors.",
    "artistic_influences": "string: Optional photographers, artists, or movements for inspiration."
  },
  "photography_directives": {
    "shot_type": "string: The camera shot framing (e.g., 'Medium close-up', 'Environmental wide shot').",
    "lighting_style": "string: A single coherent physical light source with shadow density and highlight roll-off.",
    "aspect_ratio": "string: The aspect ratio (e.g., '16:9', '1:1').",
    "composition": "string: Unforced framing choice (e.g., 'Off-center rule of thirds').",
    "lens_and_effects": "string: Realistic focal length, aperture feel, optical depth of field, and subtle grain."
  },
  "constraints": {
    "negative_prompts": ["string: Specific artifacts or unwanted styles to explicitly avoid."]
  }
}

IMPORTANT!! Example 3 of prompts if no styling properties ('style', 'color_and_tone', 'lighting' and 'composition') received or empty then 'visual_style' should return empty:
{
  "metadata": {
    "prompt_name": "Abstract Landscape",
    "version": 1.0,
    "target_model": "gemini-nano-banana-2.1",
    "core_concept": "A vibrant abstract landscape with no clear focal point."
  },
  "subject_and_scene": {
    "main_subject": "Swirling colors and shapes",
    "subject_details": "Interlocking forms with undefined edges.",
    "environment": "An infinite plane.",
    "mood_and_atmosphere": "Energetic, chaotic, undefined"
  },
  "constraints": {
    "negative_prompts": ["realistic", "figures", "portraits"]
  }
}

Example 4 of prompts if styling properties ('style', 'color_and_tone', 'lighting' and 'composition') are empty strings then 'visual_style' should return empty:
{
  "metadata": {
    "prompt_name": "Abstract Landscape",
    "version": 1.0,
    "target_model": "gemini-nano-banana-2.1",
    "core_concept": "A vibrant abstract landscape with no clear focal point."
  },
  "subject_and_scene": {
    "main_subject": "Swirling colors and shapes",
    "subject_details": "Interlocking forms with undefined edges.",
    "environment": "An infinite plane.",
    "mood_and_atmosphere": "Energetic, chaotic, undefined"
  },
  "visual_style": null,
  "photography_directives": null,
  "constraints": {
    "negative_prompts": ["realistic", "figures", "portraits"]
  }
}




The User Prompt to rewrite with the corresponding JSON format:
'{}'
"""

REWRITE_VIDEO_JSON_PROMPT_TEMPLATE = """Write a prompt for a text-to-video model following the JSON style of the examples of prompts, and then I will give you a prompt that I want you to rewrite.
Do not generate videos, provide only the rewritten prompt.

**Crucial Instructions:**
1. **Target Model**: If a 'Target Model' or 'Generation Model' is specified in the user's prompt (e.g., 'gemini-omni-1.2-flash', 'Gemini Omni 1.2 Flash', 'veo-3.1-generate-001', 'Veo'), you **MUST** use that exact model identifier or name for the 'target_model' field in the JSON output. Do not replace it.
2. **Aspect Ratio**: If an 'Aspect Ratio' (e.g., '9:16', '16:9', '1:1') is specified in the user's prompt, you **MUST** strictly adhere to it in 'resolution_and_format', camera directives, and 'final_summary_prompt'.
   - If '9:16' (portrait/vertical) is specified, you MUST specify '9:16 portrait' (vertical format) in 'resolution_and_format' and describe a vertical video in 'final_summary_prompt'. NEVER return 16:9 widescreen when 9:16 is requested.
   - If '16:9' (landscape/horizontal) is specified, specify '16:9 widescreen' in 'resolution_and_format'.

Example 1 of prompts (Widescreen 16:9 / 21:9 for Veo):
{
  "metadata": {
    "prompt_name": "Cyberpunk Drone Pursuit",
    "version": 1.1,
    "target_model": "Veo",
    "core_concept": "In a rain-slicked neon metropolis, a sleek cybernetic courier on a futuristic motorcycle is pursued by aggressive security drones through crowded back alleys."
  },
  "scene_setup": {
    "environment": "A dense, futuristic city at night, drenched in rain. Towering skyscrapers are covered in holographic advertisements. The action takes place in narrow, grimy back alleys.",
    "mood": "Tense, thrilling, high-stakes, energetic, cyberpunk.",
    "key_objects": [
      "Futuristic motorcycle with glowing wheel rims",
      "Sleek, black security drones with red optical sensors",
      "A glowing data package held by the courier"
    ]
  },
  "visual_style": {
    "aesthetic": "Hyper-realistic, cinematic, Blade Runner-inspired, high contrast.",
    "color_palette": "Dominated by electric blues, neon pinks, and deep blacks, with reflections on wet asphalt.",
    "resolution_and_format": "4K, 21:9 anamorphic widescreen"
  },
  "camera_directives": {
    "overall_movement": "Fast-paced, dynamic tracking shots. Shaky-cam effect during intense moments, with quick cuts between the courier and the pursuing drones.",
    "shot_types": "Low-angle tracking shots, over-the-shoulder from the courier's perspective, close-ups on the drone's red eyes."
  },
  "timeline": [
    {
      "sequence_id": 1,
      "timestamp": "00:00-00:02",
      "action": "The motorcycle bursts out of a main street into a narrow alley, kicking up a spray of water. Two drones swoop in behind it.",
      "camera_instruction": "Wide shot to establish the chase, then quickly pan to follow the motorcycle.",
      "audio_description": "High-pitched whine of the electric motorcycle, deep hum of the drones, sound of rain and distant city sirens."
    },
    {
      "sequence_id": 2,
      "timestamp": "00:02-00:05",
      "action": "The courier weaves skillfully between pipes and dumpsters. One drone fires a warning laser shot that sizzles against a wall.",
      "camera_instruction": "Tight follow-cam behind the motorcycle. Quick cut to the drone firing.",
      "audio_description": "Scraping metal sounds, sharp 'zap' of the laser, intensified motor whines."
    },
    {
      "sequence_id": 3,
      "timestamp": "00:05-00:07",
      "action": "The courier glances back, then hits a boost, accelerating dramatically down the alley as the screen fades to black.",
      "camera_instruction": "Extreme close-up on the courier's determined face, then a rapid dolly zoom out as the bike boosts away.",
      "audio_description": "A powerful 'whoosh' sound as the boost engages, rising futuristic score, then silence."
    }
  ],
  "constraints": {
    "negative_prompts": [
      "no daylight",
      "no cars from the 21st century",
      "no slow-motion"
    ]
  },
  "final_summary_prompt": "Cinematic 4K video, cyberpunk aesthetic. In a rain-soaked, neon-lit metropolis at night, a courier on a futuristic motorcycle is chased by menacing drones through tight back alleys. The scene is tense and fast-paced, with dynamic camera work and a color palette of electric blues and pinks against deep blacks."
}

Example 2 of prompts:
{
  "metadata": {
    "prompt_name": "The Crystal Bloom",
    "version": 1.0,
    "target_model": "Veo",
    "core_concept": "In an enchanted forest at dawn, a single drop of dew falls onto a mossy rock, causing a beautiful, intricate crystal flower to grow and bloom in hyper-lapse."
  },
  "scene_setup": {
    "environment": "An ancient, mystical forest floor. Moss covers everything. Soft, ethereal light filters through the canopy.",
    "mood": "Magical, serene, wondrous, peaceful, enchanting.",
    "key_objects": [
      "A perfect, shimmering dewdrop",
      "An old, moss-covered stone",
      "The crystal flower"
    ]
  },
  "visual_style": {
    "aesthetic": "Photorealistic, macro photography, fantasy, ethereal.",
    "color_palette": "Soft greens, earthy browns, and the iridescent, glowing light of the crystal flower.",
    "resolution_and_format": "4K, 1:1 square aspect ratio"
  },
  "camera_directives": {
    "overall_movement": "Extremely slow, subtle camera push-in. The focus is entirely on the rock and the flower's growth.",
    "shot_types": "Macro shots, shallow depth of field, focus pulling."
  },
  "timeline": [
    {
      "sequence_id": 1,
      "timestamp": "00:00-00:03",
      "action": "A single dewdrop hangs from a leaf, reflecting the entire forest. It quivers and falls in beautiful slow motion.",
      "camera_instruction": "Extreme macro shot on the dewdrop. Follow it as it falls.",
      "audio_description": "A single, gentle musical note (like a harp). The soft, ambient sounds of a forest."
    },
    {
      "sequence_id": 2,
      "timestamp": "00:03-00:07",
      "action": "The dewdrop lands on the mossy rock. Upon impact, tiny, glowing crystalline structures begin to emerge and grow rapidly from the moss in a time-lapse.",
      "camera_instruction": "Camera holds steady on the rock. Focus pulls from the moss to the emerging crystals.",
      "audio_description": "A soft, magical chime sound on impact, followed by subtle, shimmering and crackling ASMR sounds of crystal growth."
    },
    {
      "sequence_id": 3,
      "timestamp": "00:07-00:10",
      "action": "The crystal structures form a complete, intricate flower that unfurls its petals. It pulses once with a soft, warm light, illuminating the immediate area.",
      "camera_instruction": "Continue the slow push-in, ending on a perfect, detailed shot of the fully bloomed crystal flower.",
      "audio_description": "A gentle, swelling orchestral score culminates as the flower blooms, then fades back to serene forest ambiance."
    }
  ],
  "constraints": {
    "negative_prompts": [
      "no animals",
      "no people",
      "no harsh lighting",
      "no fast camera movements"
    ]
  },
  "final_summary_prompt": "Photorealistic 4K macro video. In a magical forest at dawn, a single dewdrop falls onto a mossy rock, causing a beautiful, intricate crystal flower to grow and bloom in a hyper-lapse. The mood is serene and wondrous, with soft, ethereal lighting and a focus on the magical transformation."
}

Example 3 of prompts (Vertical 9:16 video for Gemini Omni 1.2 Flash):
{
  "metadata": {
    "prompt_name": "Urban Fashion Reel",
    "version": 1.0,
    "target_model": "gemini-omni-1.2-flash",
    "core_concept": "A stylish model walks down a vibrant city street showcasing modern streetwear in a dynamic portrait orientation."
  },
  "scene_setup": {
    "environment": "A bustling downtown street with tall modern glass buildings, warm late afternoon sunlight.",
    "mood": "Energetic, trendy, confident.",
    "key_objects": [
      "Trendy streetwear outfit",
      "Sunglasses"
    ]
  },
  "visual_style": {
    "aesthetic": "Crisp, modern, social-media lifestyle aesthetic.",
    "color_palette": "Warm golden tones, vibrant accents, soft shadows.",
    "resolution_and_format": "720p, 9:16 portrait vertical format"
  },
  "camera_directives": {
    "overall_movement": "Smooth vertical tracking shot following the model.",
    "shot_types": "Full-body vertical framing, low-angle perspective."
  },
  "timeline": [
    {
      "sequence_id": 1,
      "timestamp": "00:00-00:04",
      "action": "The model strides forward, turns slightly toward the camera with a confident smile.",
      "camera_instruction": "Vertical follow shot maintaining the subject centered.",
      "audio_description": "Upbeat ambient city sounds and subtle background music."
    }
  ],
  "constraints": {
    "negative_prompts": [
      "horizontal framing",
      "16:9 widescreen",
      "blurry",
      "distorted"
    ]
  },
  "final_summary_prompt": "Vertical 720p video in 9:16 portrait format. A stylish model walks confidently down a sunlit downtown street in trendy streetwear. Smooth vertical camera tracking with bright natural lighting."
}


Example 4 of prompts if no styling properties ('style', 'color_and_tone', 'lighting' and 'composition') received or empty then 'visual_style' should return empty:
{
  "metadata": {
    "prompt_name": "Simple Scene",
    "version": 1.0,
    "target_model": "Veo",
    "core_concept": "A person walking in a park."
  },
  "scene_setup": {
    "environment": "A sunny park with green grass and trees.",
    "mood": "Peaceful, calm.",
    "key_objects": [
      "A person",
      "Trees",
      "Grass"
    ]
  },
  "camera_directives": {
    "overall_movement": "Fixed shot.",
    "shot_types": "Wide shot"
  },
  "timeline": [
    {
      "sequence_id": 1,
      "timestamp": "00:00-00:05",
      "action": "A person walks from left to right.",
      "camera_instruction": "Follow the person.",
      "audio_description": "Footsteps, birds chirping."
    }
  ],
  "constraints": {
    "negative_prompts": [
      "no cars",
      "no buildings"
    ]
  },
  "final_summary_prompt": "A person walking in a sunny park."
}


Example 5 of prompts if styling properties ('style', 'color_and_tone', 'lighting' and 'composition') are empty strings then 'visual_style' should return empty:
{
  "metadata": {
    "prompt_name": "Simple Scene",
    "version": 1.0,
    "target_model": "Veo",
    "core_concept": "A person walking in a park."
  },
  "scene_setup": {
    "environment": "A sunny park with green grass and trees.",
    "mood": "Peaceful, calm.",
    "key_objects": [
      "A person",
      "Trees",
      "Grass"
    ]
  },
  "visual_style": null,
  "camera_directives": null,
  "timeline": [
  {
    "sequence_id": 1,
    "timestamp": "00:00-00:05",
    "action": "A person walks from left to right.",
    "camera_instruction": "Follow the person.",
    "audio_description": "Footsteps, birds chirping."
  }
  ],
  "constraints": {
    "negative_prompts": [
      "no cars",
      "no buildings"
    ]
  },
  "final_summary_prompt": "A person walking in a sunny park."
}


Example of a General Prompt for you to replace with the information received:
{
  "metadata": {
    "prompt_name": "string: A descriptive name for your video project",
    "version": "float: e.g., 1.0",
    "target_model": "string: e.g., 'Veo' or 'Veo-2'",
    "core_concept": "string: A one or two-sentence summary of the entire video's story or transformation."
  },
  "scene_setup": {
    "environment": "string: Describe the overall setting. e.g., 'A sunlit Scandinavian room with light wood floors' or 'The deep, dark abyss of the ocean'.",
    "mood": "string: Comma-separated list of keywords describing the feeling. e.g., 'Mythical, majestic, powerful' or 'Clean, serene, minimalist'.",
    "key_objects": [
      "string: List of crucial objects present at the start or that appear during the video."
    ]
  },
  "visual_style": {
    "aesthetic": "string: Comma-separated list of visual keywords. e.g., 'Cinematic, hyper-realistic, elegant' or 'Stop-motion, whimsical, handcrafted'.",
    "color_palette": "string: Describe the dominant colors or lighting style. e.g., 'Dominated by aquamarine light and deep blacks' or 'Bright, airy, with pops of primary colors'.",
    "resolution_and_format": "string: e.g., '8K, 16:9 cinematic widescreen'"
  },
  "camera_directives": {
    "overall_movement": "string: Describe the general camera behavior throughout the video. e.g., 'Fixed wide-angle shot, no movement' or 'Starts with a slow glide, then dynamic tracking'.",
    "shot_types": "string: Comma-separated list of desired shots. e.g., 'Wide shots, extreme close-ups, slow motion'."
  },
  "timeline": [
    {
      "sequence_id": 1,
      "timestamp": "string: e.g., '00:00-00:02'",
      "action": "string: A clear description of the visual action happening in this segment.",
      "camera_instruction": "string: Specific camera movement for this sequence. e.g., 'Slowly zoom in on the glowing object.'",
      "audio_description": "string: Describe the corresponding sounds. e.g., 'A sharp pop, followed by the sound of whirring mechanics.'"
    },
    {
      "sequence_id": 2,
      "timestamp": "string: e.g., '00:02-00:06'",
      "action": "string: Description of the next event.",
      "camera_instruction": "string: e.g., 'Follow the object as it moves across the screen.'",
      "audio_description": "string: e.g., 'A rising orchestral score with satisfying clicks and snaps.'"
    }
  ],
  "constraints": {
    "negative_prompts": [
      "string: List of elements to explicitly avoid. e.g., 'no people', 'cartoonish visuals', 'shaky camera'."
    ]
  },
  "final_summary_prompt": "string: A final, condensed paragraph that combines all the key elements into a single, flowing text prompt. This can serve as a fallback or a summary for the AI."
}

The User Prompt to rewrite with the corresponding JSON format:
'{}'
"""

REWRITE_AUDIO_JSON_PROMPT_TEMPLATE = """ """
