"""Fixed performance and retrieval inputs shared with the report."""
SHORT = "Write a practical checklist for keeping a small public library organized during a busy week."
LONG = "\n".join(
    f"Branch {index:02} logs book returns at opening, checks shelves at midday, and reserves two bins for repairs."
    for index in range(1, 25)
) + "\nConvert the branch notes above into a practical checklist. Include staffing, tracking, and handover."
DOCUMENTS = [
    "Comets shed gas and dust as they approach the Sun.",
    "The community library closes at noon on Saturdays.",
    "Bread dough rises when yeast releases carbon dioxide.",
    "A bicycle chain transfers motion from the pedals to the wheel.",
    "The museum stores fragile paintings in a cool room.",
    "Tomato seedlings need light after they sprout.",
    "Snow depth is measured with a marked ruler.",
    "The train crosses the river on a steel bridge.",
]
QUERIES = [("Why does bread dough rise?", 2), ("When does the library close on Saturday?", 1),
           ("What makes a comet release dust?", 0), ("How does pedaling turn a bike wheel?", 3)]
