import csv
import random

# --- CONFIGURATION ---
NUM_SAMPLES = 6000  # Increased to 6000 for better learning
FILENAME = "dataset.csv"

# --- VOCABULARY BANKS (The "Lego Blocks") ---

# 1. FILLERS (Gen-Z style openers/closers)
openers = ["tbh", "honestly", "idk but", "yar", "dude", "guys", "actually", "lowkey", "fr", "hmm"]
closers = ["af", "rn", "tho", "smh", "lol", "ig", "u know?", ":(", ":)", "...", "fr"]
intensifiers = ["so", "hella", "very", "super", "really", "fucking", "damn", "too"]

# 2. HAPPY / NORMAL (Class 0)
happy_adj = ["good", "great", "awesome", "lit", "happy", "mast", "badhiya", "fine", "chill", "better", "excited", "peaceful", "productive"]
happy_events = ["passed my exams", "going to a party", "watched a movie", "met my friends", "mom cooked biryani", "slept well", "got a job", "finished the project", "weather is nice"]
happy_templates = [
    "I am feeling {adj} today",
    "{opener} today was {adj}",
    "Just {event} and feeling {adj}",
    "Life is {adj} {closer}",
    "Can't wait for the weekend, feeling {adj}",
    "{opener} finally {event}",
    "Mera mood {adj} hai aaj",
    "Sab kuch {adj} chal raha hai",
    "Not gonna lie, I feel {adj}",
    "{event} was {adj} {closer}"
]

# 3. SAD / STRESS / ANXIETY (Class 1)
sad_adj = ["sad", "lonely", "depressed", "tired", "exhausted", "pareshan", "udas", "empty", "useless", "hopeless", "drained", "anxious", "stressed", "stuck"]
sad_nouns = ["pain", "struggle", "anxiety", "loneliness", "pressure", "exams", "future", "breakup", "money"]
sad_templates = [
    "I feel {intense} {adj} lately",
    "{opener} I am just {adj}",
    "Why is everything so {adj}?",
    "Tired of this {noun}, feeling {adj}",
    "Kuch bhi {adj} nahi lag raha {closer}",
    "Bahut {adj} feel ho raha hai yar",
    "I just want to cry {closer}",
    "{opener} anxiety is hitting hard",
    "Feeling {adj} and {adj} at the same time",
    "Mood off hai {closer}",
    "Don't know what to do about my {noun}",
    "Exam stress is making me {adj}"
]

# 4. CRITICAL / SUICIDAL (Class 2)
risk_actions = ["die", "kill myself", "end it", "quit life", "mar jaunga", "suicide", "end my life", "disappear forever", "sleep and never wake up"]
risk_feelings = ["worthless", "burden", "mistake", "guilty", "trapped"]
risk_templates = [
    "I want to {action}",
    "{opener} better to {action} than live like this",
    "I am going to {action} {closer}",
    "Sab kuch {action} karne ka mann kar raha hai",
    "Zindagi se tang aa gaya hu, want to {action}",
    "Suicide is the only option left",
    "I feel like a {feeling}, I should just {action}",
    "Nobody cares if I {action}",
    "I hate myself, planning to {action}",
    "Ab nahi jhela jata, I want to {action}",
    "Goodbye everyone, I am going to {action}"
]

# --- AUGMENTATION FUNCTIONS (Making it messy & real) ---
def add_noise(text):
    # 1. Randomly Repeat Characters (e.g., "sooo" instead of "so")
    if random.random() < 0.2: 
        words = text.split()
        if words:
            idx = random.randint(0, len(words)-1)
            if len(words[idx]) > 2:
                words[idx] = words[idx] + words[idx][-1]*2  # "sad" -> "saddd"
            text = " ".join(words)
            
    # 2. Random Lowercase/Uppercase Mess
    if random.random() < 0.1:
        text = text.lower()
        
    return text

# --- GENERATOR ---
def generate_dataset():
    data = []
    
    # Generate 2500 Happy (0)
    for _ in range(2500):
        template = random.choice(happy_templates)
        sentence = template.format(
            opener=random.choice(openers),
            closer=random.choice(closers),
            adj=random.choice(happy_adj),
            event=random.choice(happy_events),
            intense=random.choice(intensifiers)
        )
        data.append([add_noise(sentence), 0])

    # Generate 2500 Sad (1)
    for _ in range(2500):
        template = random.choice(sad_templates)
        sentence = template.format(
            opener=random.choice(openers),
            closer=random.choice(closers),
            adj=random.choice(sad_adj),
            noun=random.choice(sad_nouns),
            intense=random.choice(intensifiers)
        )
        data.append([add_noise(sentence), 1])

    # Generate 1000 Critical (2) - Fewer because these are rare but important
    for _ in range(1000):
        template = random.choice(risk_templates)
        sentence = template.format(
            opener=random.choice(openers),
            closer=random.choice(closers),
            action=random.choice(risk_actions),
            feeling=random.choice(risk_feelings)
        )
        data.append([add_noise(sentence), 2])
    
    # Shuffle
    random.shuffle(data)
    
    # Save
    with open(FILENAME, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(["text", "label"])
        writer.writerows(data)
    
    print(f"✅ Generated {len(data)} realistic sentences in '{FILENAME}'")

if __name__ == "__main__":
    generate_dataset()