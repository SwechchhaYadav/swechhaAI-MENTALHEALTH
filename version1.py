import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os
import random
import datetime

# --- SYSTEM SETUP ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

print("🌱 Initializing MindMate AI... (Please wait)")
try:
    model = tf.keras.models.load_model('mental_health_model.h5')
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
except Exception as e:
    print(f"❌ Critical Error: Could not load model files. {e}")
    exit()

# --- GLOBAL STATE (Memory) ---
session_state = {
    "last_context": "general",
    "risk_level": "NORMAL"
}

# --- 1. THE TRANSLATOR (Cleaning & Normalization) ---
def clean_text(text):
    text = str(text).lower()
    slang_dict = {
        # --- SAFETY / ABUSE TRIGGERS ---
        "molest": "abuse", "molestation": "abuse", "gandi harkat": "abuse",
        "zabardasti": "abuse", "touch": "abuse", "bad touch": "abuse",
        "rape": "abuse", "assault": "abuse", "forced": "abuse",
        "road pe": "unsafe", "chheda": "abuse", "eve teasing": "abuse",
        
        # --- SYMPTOMS ---
        "insomnia": "tired", "neend nahi": "tired",
        "panic": "scared", "ghabrahat": "anxious", "darr": "scared",
        "empty": "lonely", "suna": "lonely",
        "mar jaunga": "suicide", "khatam": "suicide",
        
        # --- GENERAL SLANG ---
        "idk": "confused", "af": "very",
        "tension": "stress", "phat rahi": "scared",
        "breakup": "heartbroken",
        
        # --- HELP REQUESTS (Variations) ---
        "solution": "help", "kasa karu": "help", "upay": "help", 
        "niklu": "help", "bachao": "help"
    }
    for slang, full_form in slang_dict.items():
        if slang in text:
            text = text.replace(slang, full_form)
    return text

# --- 2. THE CONTEXT DETECTOR ---
def get_context(text):
    # 1. ABUSE / SAFETY (HIGHEST PRIORITY) 🚨
    if any(w in text for w in ["abuse", "molest", "zabardasti", "gandi", "touch", "rape", "unsafe", "police", "road", "ladke", "chheda"]):
        return "abuse"

    # 2. GRIEF / LOSS 🕯️
    if any(w in text for w in ["death", "diet", "mar gaye", "gone", "loss", "nahi rahe", "papa", "mummy", "miss"]):
        return "grief"

    # 3. ACADEMIC 📚
    if any(w in text for w in ["exam", "study", "padhai", "fail", "marks", "syllabus", "book", "focus"]):
        return "study"
    
    # 4. SLEEP / HEALTH 😴
    if any(w in text for w in ["neend", "sleep", "thakan", "tired", "body", "pain"]):
        return "sleep"
    
    # 5. ANXIETY 💓
    if any(w in text for w in ["ghabrahat", "anxious", "heartbeat", "darr", "scared", "phat"]):
        return "anxiety"
    
    # 6. RELATIONSHIP 💔
    if any(w in text for w in ["breakup", "ex", "love", "dhoka", "cheat", "bf", "gf", "dil"]):
        return "relationship"

    # 7. LONELINESS 🍂
    if any(w in text for w in ["akela", "lonely", "alone", "koi nahi", "dost"]):
        return "lonely"

    return "general"

# --- 3. THE ADVISOR (Solution Engine) ---
def get_advice(context):
    """Returns bullet-point suggestions based on context"""
    
    if context == "abuse":
        return (
            "🛡️ **Safety Steps (Tu akeli nahi hai):**\n"
            "   1. **Immediate Safety:** Agar abhi safe nahi hai, toh bhid (crowd) mein ja.\n"
            "   2. **Speak Up:** Chup mat rehna. Trust me, yeh teri galti nahi hai.\n"
            "   3. **Call Help:** Dial 1091 (Women Helpline) or 100. \n"
            "   4. **Share:** Kisi ek reliable dost ya family member ko abhi bata."
        )
    
    if context == "anxiety":
        return (
            "🧘 **Grounding Technique (Try this now):**\n"
            "   1. **5-4-3-2-1:** 5 cheezein dekh, 4 cheezein touch kar, 3 awaazein sunn.\n"
            "   2. **Breathe:** 4 second saans le... 4 second hold kar... 4 second chhod.\n"
            "   3. **Water:** Thanda paani pi, brain reset hoga."
        )
    
    if context == "study":
        return (
            "📚 **Focus Hacks:**\n"
            "   1. **Pomodoro:** 25 min padh, 5 min break. Bas start kar.\n"
            "   2. **Small Goals:** Pura syllabus mat dekh, bas next 1 topic utha.\n"
            "   3. **Lo-Fi Music:** Headphones laga aur duniya off kar de."
        )
        
    if context == "grief":
        return (
            "🕯️ **Healing Steps:**\n"
            "   1. **Let it out:** Rona kamzori nahi hai, release hai. Ro le.\n"
            "   2. **Talk:** Unke baare mein baat kar, unhe yaad rakhna healing hai.\n"
            "   3. **Time:** Aaj ka din mushkil hai, kal thoda behtar hoga."
        )
        
    if context == "sleep":
        return "😴 **Sleep Tips:** Phone side rakh. 4-7-8 Breathing try kar. Aankhein band rakh chahe neend na aaye."
        
    # Generic Fallback
    return "💙 **Suggestion:** Ek lambi saans le. Paani pi. Kisi close dost ko call kar. Tu akela nahi hai."

# --- 4. THE PSYCHOLOGIST (Response Logic) ---
def get_response(risk, context, user_text):
    
    # CHECK 1: Is user asking for a SOLUTION? (Advice Mode)
    # Catches: "how", "kya karu", "next step", "kiya karu", "guide me"
    triggers = [
        "how", "kasa", "kya", "kiya", "karu", "karo",      # Hindi variations
        "solution", "help", "tips", "upay", "tarika",      # Direct requests
        "overcome", "thik", "next", "step", "guide",       # Action words
        "what to do", "what should i do"                   # Phrases
    ]
    
    user_text_lower = user_text.lower()
    if any(t in user_text_lower for t in triggers):
        return get_advice(context)

    # CHECK 2: CONTEXT-SPECIFIC VALIDATION (Listener Mode)
    
    if context == "abuse":
        return random.choice([
            "I believe you. Yeh sunna mere liye bohot painful hai, par main tere saath hu. It's NOT your fault. 🛡️",
            "Tu bohot brave hai jo yeh share kiya. Please khud ko blame mat karna. Kya tu abhi safe jagah par hai? 🛑",
            "I am listening. Aisi situation mein darr lagna normal hai. Main yahi hu. Take your time. 💙"
        ])

    if context == "grief":
        return random.choice([
            "I am so sorry. Unki jagah koi nahi le sakta. Rona aa raha hai toh ro le, main yahi hu. 🕯️",
            "Bahut himmat chahiye yeh kehne ke liye. Unki yaadein humesha tere saath rahengi. 🥀"
        ])

    if context == "study":
        return random.choice([
            "Exam ka stress dimaag kharab kar deta hai na? Par tu machine nahi hai, thoda saans le. 📚",
            "Fail hone ka darr lag raha hai? Sunn, marks important hain par teri mental health se zyada nahi. 💪"
        ])
        
    if context == "anxiety":
        return random.choice([
            "Saans le... (Inhale... Exhale). Main yahi hu. Yeh feeling temporary hai, guzar jayegi. 🌬️",
            "Aisa lag raha hai sab control se bahar hai? Focus sirf agle 5 minute pe kar. 🧘"
        ])
        
    if context == "relationship":
         return random.choice([
            "Dil tootna sabse ganda dard hai. Rona hai toh ro le. Main sun raha hu. 💔",
            "Woh insaan chala gaya, par teri value kam nahi hui. Khud ko blame mat kar. ❤️‍🩹"
        ])

    if context == "lonely":
         return random.choice([
            "Akela feel kar raha hai? Kabhi kabhi sabko hota hai. Dost se baat karega? 📞",
            "Main hu na. Tu akela nahi hai. Bata kya chal raha hai dimag mein? 🫂"
        ])

    # --- DEFAULT SUPPORT ---
    if risk == "CRITICAL":
        return "Mujhe teri chinta ho rahi hai. Please promise kar tu kuch galat nahi karega. Kisi dost se baat kar. 🆘"
    
    if risk == "MODERATE" or risk == "LOW": 
        return random.choice([
            "Awaaz mein thakan lag rahi hai. Dil halka karle, main sun raha hu. 💙",
            "Main samajh sakta hu. Kabhi kabhi bas 'not okay' hona bhi okay hai. Aur bata? 🍃",
            "Bhojh utha ke mat chal. Yahan tu safe hai, sab bol de. 🫂"
        ])

    return "Sahi hai! Teri positivity dekh ke accha laga. Keep shining! ✨"


# --- 5. MAIN CHAT LOOP ---
print("\n" + "="*50)
print("       🎓 MINDMATE AI: STUDENT COMPANION       ")
print("="*50)

patient_name = input("Enter Patient Name: ")
start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

with open("chat_log.txt", "a", encoding="utf-8") as f:
    f.write(f"\n{'='*30}\n📂 NEW SESSION\n👤 Patient: {patient_name}\n🕒 Time:    {start_time}\n{'='*30}\n")

print(f"\n👋 Hello {patient_name}, I am MindMate. (Type 'quit' to exit)")

while True:
    try:
        user_input = input("\n👤 You: ")
        if user_input.lower() == 'quit':
            print("\n👋 Take care! Exiting...")
            break
        
        # 1. Cleaning
        cleaned_text = clean_text(user_input)
        
        # 2. Context Detection with "STICKY MEMORY"
        detected_context = get_context(cleaned_text)
        
        # LOGIC: If we were talking about Abuse, DON'T switch to General easily.
        if session_state["last_context"] == "abuse":
            if detected_context == "general":
                active_context = "abuse" # FORCE STICKY
            else:
                active_context = detected_context 
                session_state["last_context"] = active_context
        else:
            if detected_context != "general":
                session_state["last_context"] = detected_context
            active_context = session_state["last_context"]

        # 3. Model Prediction
        seq = tokenizer.texts_to_sequences([cleaned_text])
        padded = pad_sequences(seq, maxlen=20, padding='post')
        prediction = model.predict(padded, verbose=0)[0]
        ai_choice = np.argmax(prediction) # 0=Happy, 1=Sad, 2=Danger
        
        # 4. Risk Logic
        risk_label = "NORMAL"
        
        danger_keywords = ["suicide", "kill", "die", "marna", "khatam", "end it"]
        if any(w in cleaned_text for w in danger_keywords):
            ai_choice = 2
        
        # Force Critical Risk if Context is Abuse
        if active_context == "abuse":
            risk_label = "CRITICAL"
        elif ai_choice == 2:
            risk_label = "CRITICAL"
        elif ai_choice == 1:
            risk_label = "MODERATE"
        
        # 5. Get Response
        bot_reply = get_response(risk_label, active_context, user_input)
        
        # Display
        print(f"🤖 MindMate (Risk: {risk_label}): {bot_reply}")
        
        # Log
        with open("chat_log.txt", "a", encoding="utf-8") as f:
            f.write(f"[{patient_name}]: {user_input}\n")
            f.write(f"[MindMate]: {bot_reply} (Risk: {risk_label})\n")
            f.write("-" * 20 + "\n")

    except Exception as e:
        print(f"⚠️ Error: {e}")