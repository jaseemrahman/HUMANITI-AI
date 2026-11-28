"""Human reviewer notes for the sample classes (tutor names removed). Used to calibrate the judge.

Labels: the brief asks for 4 levels; the samples come in 5 folders, so "weak" and "known quality issue"
both map to Poor.
"""

REVIEWER_NOTES = {
    "B491_excellent": ("Excellent", "Good one-to-one interaction; branded background used; asked questions by "
                       "calling students individually; could also play topic-related videos and share homework."),
    "B472_excellent": ("Excellent", "Good rapport building; considers everyone in the class; asks questions "
                       "individually; homework given."),
    "B552_good": ("Good", "Good intro; fixed 8x8 background; homework given; needs more pleasant interaction."),
    "B435_good": ("Good", "Good introduction; considers everyone in class; asks questions individually with "
                  "everyone; should give homework."),
    "B516_average": ("Average", "Kept 8x8 background; individually considers each child at the beginning and "
                     "during puzzle solving; homework given; some clarity issues while keeping the background."),
    "B435_average": ("Average", "Background present; one-to-one attention; asks questions individually; needs "
                     "more energetic communication and more pleasant interaction; should give homework; should "
                     "sit somewhere with better light."),
    "B558_weak": ("Poor", "Background kept; needs a better intro and conclusion; should give new joiners time "
                  "for self-introduction; needs more energetic and pleasant interaction."),
    "B482_weak": ("Poor", "Background kept; asks questions individually; jumps straight into revision of the "
                  "previous class without proper rapport building; no time for new joiners to introduce "
                  "themselves; tutor camera was sometimes off while teaching."),
    "B392_quality": ("Poor", "Interaction present but no branded background; needs happier interaction with the "
                     "kids; has been told about quality issues several times."),
    "B441_quality": ("Poor", "Background kept but the tutor's face cannot be seen; entered the class directly "
                     "without rapport building; needs happier communication."),
}

# What the company's reviewers look for (derived from the notes above).
RUBRIC = [
    ("opening_rapport", "Warm greeting and rapport building before teaching (not jumping straight into content)."),
    ("new_joiner_intros", "New or late joiners are welcomed and given time to introduce themselves."),
    ("individual_engagement", "Tutor calls on children individually by name, asks questions, includes everyone."),
    ("teaching_clarity", "Clear explanations, logical structure, revision linked to the new topic."),
    ("practice_puzzles", "Children solve puzzles / practice positions actively, not just listen."),
    ("energy_warmth", "Energetic, pleasant, happy tone; praise and encouragement."),
    ("homework_closing", "Homework given; proper conclusion / recap and goodbye."),
    ("camera_presentation", "Tutor camera on, face clearly visible, good lighting, official 8x8 branded background."),
]
