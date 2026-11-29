"""Curated statements from the project's held-out test partition.

The partition was reconstructed from the public Combined Data.csv using the same
cleaning, stratified 80/20 split, and random_state=42 as the deployed artifact.
The labels are dataset-provided categories, not independently verified diagnoses.
"""


HELDOUT_TEST_SAMPLES = [
    {
        "statement": "It's a habit from elementary school if I think about something I'll get worried I can't sleep",
        "label": "Anxiety",
    },
    {
        "statement": "Are there any natural remedies for anxiety? Hello people, I wanted to know if there's any natural remedies for anxiety? Suggestions would help.",
        "label": "Anxiety",
    },
    {
        "statement": "Oh my, I'm the one who's worried :(",
        "label": "Anxiety",
    },
    {
        "statement": "Been on the downward side lately. Would you guys pray, send good vibes, remember me in meditation, sacrifice a goat or whatever you do? I could really use the boost. Thanks guys.",
        "label": "Bipolar",
    },
    {
        "statement": "Getting out of bed in morning How does anyone get up in the morning? I work from home and won’t get up til my morning meeting and will just keep snoozing my alarm cause I feel so depressed and all I wanna do is sleep.",
        "label": "Bipolar",
    },
    {
        "statement": "diagnosed later in life Has anyone else been diagnosed bipolar after the age of 35?",
        "label": "Bipolar",
    },
    {
        "statement": "i ve always joked about depression but lately i ve found myself facing overwhelming feeling of a sadness that can t be described in word i pray i have it in me to face this and not get consumed by it",
        "label": "Depression",
    },
    {
        "statement": "Why is it so hard to find someone to talk to these days? I mean IRL, not online. Feeling lonely",
        "label": "Depression",
    },
    {
        "statement": "and just when it wa the most painful when i had sunk so deep into my depression that i could sink no further",
        "label": "Depression",
    },
    {
        "statement": "i stayed home because i wasn't feeling well.",
        "label": "Normal",
    },
    {
        "statement": "want to play resident evil but school and work getting in the way",
        "label": "Normal",
    },
    {
        "statement": "again not according to expectations",
        "label": "Normal",
    },
    {
        "statement": "Rumination Can't stop ruminating on failed friendship/crush I haven't seen or talked to them in year's but I just can't let it go completely 😔",
        "label": "Personality disorder",
    },
    {
        "statement": "Paralyzed with choice I know I should just message, should just talk to them, but I feel paralyzed and afraid, this sucks",
        "label": "Personality disorder",
    },
    {
        "statement": "everytime I think a potential relationship is on the cusp of improving, I end up being wrong and then I go back to being alone",
        "label": "Personality disorder",
    },
    {
        "statement": "What are your favorite stress management techniques? Hi - I'm looking to try new things to help manage stress - any ideas?",
        "label": "Stress",
    },
    {
        "statement": "I'm burnt out. What is the most effective way to get unburnt? Looking for the best ways to relieve stress before starting a new job. I don't believe in mediation or yoga so those are out of the question.",
        "label": "Stress",
    },
    {
        "statement": "I need to make a decision now. My whole course of life is depending on the wisdom of redditors. share with me your thoughts so that i may add to my own. please help. Thanks for your time.",
        "label": "Stress",
    },
    {
        "statement": "i no longer would like to participate. i feel done",
        "label": "Suicidal",
    },
    {
        "statement": "it is the final countdown. I just lost my one reason to stay alive and i do not know what to do.",
        "label": "Suicidal",
    },
    {
        "statement": "I need good reasons not to. Please help me? I simply want to die.",
        "label": "Suicidal",
    },
]
