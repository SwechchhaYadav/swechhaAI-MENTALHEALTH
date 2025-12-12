import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os
import random
import datetime
import re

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

# --- GLOBAL STATE ---
session_state = {
    "last_context": "general",
    "risk_level": "NORMAL",
    "details": {"relation": None, "location": None},
    "step": None,
    "current_entertainment": None
}

# --- 0. KNOWLEDGE BASE ---
knowledge_base = {
    "sleep": {
        "intro": "Neend na aana normal stress ki wajah se bhi ho sakta hai. **Kya aap symptoms check karna chahenge?** 🧐",
        "symptoms": "📉 **Insomnia Signs:**\n1. Raat bhar karwatein badalna.\n2. Subah thakan.\n3. Chidchidapan.\n👉 **Kya aisa roz ho raha hai?**"
    },
    "demotivation": {
        "reasons": "🧠 **Scientific Reasons:**\n1. **Dopamine Crash** (Reels dekh ke brain thak gaya).\n2. **Burnout** (Bina break liye kaam).\n👉 **Solution janna hai?**"
    },
    "entertainment": {
        "songs": ["🎵 **'Kar Har Maidaan Fateh'**", "🎵 **'Believer'**", "🎵 **'Zinda'**", "🎵 **'Apna Time Aayega'**"],
        "movies": ["🎬 **'12th Fail'**", "🎬 **'Chhichhore'**", "🎬 **'3 Idiots'**"],
        "books": ["📚 **'Atomic Habits'**", "📚 **'Can't Hurt Me'**", "📚 **'The Alchemist'**"],
        "jokes": ["😂 **Fact:** Padhai = Gravity! 🍎", "😂 **Hack:** Can't do it? Sleep! 😴"]
    },
    "fallbacks": [
        "Main sun raha hu. **Aur batao, kya chal raha hai dimaag mein?** 💙",
        "Hmm, samajh gaya. **Kuch aur share karna hai?** ✨",
        "Main yahi hu. Take your time. 🧘‍♂️"
    ]
}

# --- 1. THE TRANSLATOR ---
def clean_text(text):
    text = str(text).lower()
    slang_dict = {
        # Greetings
        "hey": "greeting", "hi": "greeting", "hello": "greeting", "salam": "greeting",
        
        # Distress Menu
        "parishan": "general_distress", "pareshan": "general_distress",
        "tension": "general_distress", "worried": "general_distress",
        "dikkat": "general_distress", "problem": "general_distress",
        "uljan": "general_distress", "confused": "general_distress", "stressed": "general_distress",
        "samaj nahi": "general_distress",
        
        # Menu Selections
        "1": "love_issue", "love": "love_issue", "pyar": "love_issue", "relationship": "love_issue",
        "2": "family_issue", "family": "family_issue", "ghar": "family_issue", "parents": "family_issue",
        "3": "career_issue", "career": "career_issue", "padhai": "career_issue", "job": "career_issue", "study": "career_issue",
        "4": "sleep_issue", "sleep": "sleep_issue", "neend": "sleep_issue",
        
        # Abuse
        "mollest": "abuse", "molest": "abuse", "gandi harkat": "abuse",
        "galat kam": "abuse", "kharab kam": "abuse", "bad touch": "abuse",
        "safe nahi": "unsafe", "not safe": "unsafe",
        "solution": "help", "bachao": "help",
        
        # Demotivation & Sadness (Added 'depressed')
        "not feeling good": "demotivation", "demotivate": "demotivation", "demotivated": "demotivation",
        "low feel": "demotivation", "sad feel": "demotivation", "sad hu": "sadness",
        "mann nahi": "demotivation", "bekar": "demotivation",
        "kuch karne ka man": "demotivation", "karna ka man": "demotivation",
        "accha feel nahi": "demotivation", "acha feel nahi": "demotivation",
        "mahsus": "feel", "mehsoos": "feel", 
        "worthless": "demotivation", "useless": "demotivation",
        "reason": "wajah", "kuy": "kyu",
        
        "depressed": "sadness", "depression": "sadness", # <--- NEW MAPPINGS
        "anxiety": "sadness", "lonely": "sadness",
        
        # Sleep
        "insomia": "sleep_issue", "insomnia": "sleep_issue",
        
        # Happy
        "khush": "happy_moment", "happy": "happy_moment", "mast": "happy_moment",
        
        # Requests
        "song": "music", "gana": "music", "movie": "movie", "joke": "joke",
        "helpline": "helpline", "number": "helpline", "call": "helpline",
        
        # Acknowledgements
        "thankyou": "gratitude", "thanks": "gratitude", "ok": "acknowledgement",
        "accha": "acknowledgement", "rehne do": "rejection", "chodo": "rejection",
        "nahi chahiye": "rejection", "kuch nahi": "rejection", "khas nahi": "rejection",
        "bas aise hi": "rejection",
        
        "haan": "yes", "han": "yes", "yup": "yes", "ji": "yes",
        "na": "no", "nahi": "no", "nope": "no"
    }
    for slang, full_form in slang_dict.items():
        pattern = r'\b' + re.escape(slang) + r'\b'
        text = re.sub(pattern, full_form, text)
    return text

# --- 2. DETAIL EXTRACTOR ---
def extract_details(text):
    text = text.lower()
    relations = ["uncle", "mama", "chacha", "bhai", "cousin", "friend", "dost", "neighbor", "father", "papa", "bf", "stranger"]
    for r in relations:
        if r in text: session_state["details"]["relation"] = r

# --- 3. CONTEXT DETECTOR ---
def get_context(text):
    if any(w in text for w in ["abuse", "molest", "zabardasti", "gandi", "touch", "rape", "unsafe", "police", "road", "ladke"]): return "abuse"
    if any(w in text for w in ["career_issue", "exam", "study", "padhai", "fail", "marks", "syllabus", "book", "focus"]): return "career"
    if any(w in text for w in ["neend", "sleep", "thakan", "tired", "body", "pain", "sleep_issue"]): return "sleep"
    if any(w in text for w in ["demotivation", "low", "sad", "bekar", "mann", "feeling good", "mood", "wajah", "reason", "worthless"]): return "demotivation"
    if any(w in text for w in ["happy_moment", "enjoy"]): return "happy"
    if any(w in text for w in ["love_issue", "breakup", "dhoka", "cheat", "dil"]): return "love"
    if any(w in text for w in ["family_issue", "ghar", "parents"]): return "family"
    if any(w in text for w in ["general_distress"]): return "distress_menu" 
    if any(w in text for w in ["sadness", "bad_feel", "sad hu", "bura feel"]): return "sadness"
    
    return "general"

# --- 4. THE ADVISOR ---
def get_advice(context):
    if context == "abuse": return "🛡️ **EMERGENCY SAFETY PLAN:**\n1. **RUN** to a crowd.\n2. **SCREAM** for help.\n3. **CALL 100 or 1091**."
    if context == "sleep": return "😴 **Sleep Solution:**\n1. **4-7-8 Breathing Rule.**\n2. **No Screens** 1 hour before bed."
    if context == "demotivation": return "💪 **Solution:**\n1. **Small Wins.**\n2. **Touch Grass.**\n3. **Socialize.**"
    if context == "love": return "💙 **Relationship Advice:**\nSpace do, communicate karo, aur khud ko time do. Sab theek ho jayega."
    if context == "family": return "🏠 **Family Advice:**\nKabhi kabhi shant rehna behtar hota hai. Jab gussa thanda ho tab baat karo."
    if context == "career": return "📚 **Career/Study Advice:**\nEk time pe ek cheez focus karo. Pomodoro technique try karo."
    return "💙 Suggestion: Deep breathe. Drink water."

# --- HELPER ---
def get_entertainment(category):
    session_state["current_entertainment"] = category
    session_state["step"] = None
    content = random.choice(knowledge_base["entertainment"][category + "s"])
    return f"{content}\n\n👉 **Kaisa laga? Ek aur {category} chahiye?** (Haan/Nahi)"

# --- 5. THE PSYCHOLOGIST (Logic Flow) ---
def get_response(risk, context, user_text):
    
    # PRIORITY 1: EMERGENCY
    if context == "abuse":
        unsafe_triggers = ["unsafe", "not safe", "safe nahi", "darr", "scared", "khatra", "akeli", "no"]
        if any(t in user_text for t in unsafe_triggers): 
            if "problem" not in user_text: return get_advice("abuse")
        if "helpline" in user_text: return "📞 **Helpline:** 100, 1091, 1098. Call karo! 🛡️"
        
        if session_state["step"] == "safety_check":
            if "yes" in user_text:
                session_state["step"] = "details_check"
                return "Shukar hai ki tum safe ho. 💙\n**Kya tum details share karna chahte ho ya main tumhe Helpline Numbers du?**"
            elif "no" in user_text: return get_advice("abuse")

        session_state["step"] = "safety_check"
        rel = session_state["details"]["relation"]
        if rel: return f"I believe you. **{rel}** ne aisa kiya... **Kya tu abhi safe jagah par hai?** 🛑"
        return "I believe you. Yeh sunna mere liye painful hai. **Kya tu abhi safe jagah par hai?** 🛑"

    # PRIORITY 2: ENTERTAINMENT
    ent_map = {"joke": "joke", "music": "song", "movie": "movie", "book": "book"}
    for keyword, category in ent_map.items():
        if keyword in user_text: return get_entertainment(category)
    if "more" in user_text or ("yes" in user_text and session_state["current_entertainment"]):
        cat = session_state["current_entertainment"]
        if cat: return get_entertainment(cat)

    solution_triggers = ["how", "kasa", "karu", "solution", "help", "tips", "upay", "step"]
    if any(t in user_text for t in solution_triggers): return get_advice(context)

    # PRIORITY 3: CLOSING & GREETINGS
    closing_triggers = ["gratitude", "acknowledgement", "thank", "thx"]
    is_closing = any(t in user_text for t in closing_triggers)
    
    # --- FIXED LOGIC: Use Regex to find Whole Word 'no' ---
    # This prevents "now", "know", "nothing" from triggering rejection.
    has_no = re.search(r'\bno\b', user_text) is not None
    is_rejection = (has_no or "rejection" in user_text) and session_state["step"] is None
    
    if is_closing or is_rejection:
        session_state["step"] = None 
        session_state["current_entertainment"] = None
        if context == "happy": return "Hamesha aise hi khush raho! ✨"
        return "Theek hai. Agar kuch aur baat karni ho ya help chahiye, toh main yahi hu. Take care! ✨"
    
    if "greeting" in user_text: return "Hey! Main yahi hu. **Kaise ho aaj?** 💙"

    # PRIORITY 4: CONTEXT FLOWS
    if context == "distress_menu":
        return "Main samajh sakta hu... **Kya inme se kisi cheez ko lekar pareshani hai?** (1. Love, 2. Family, 3. Career, 4. Sleep)"

    if context in ["love", "family", "career"]: return get_advice(context)

    if context == "happy":
        if session_state["step"] is None:
            session_state["step"] = "asked_good_news"
            return random.choice(["Sunke bohot accha laga! 🎉 **Batao, aaj kya special hua?**"])
        if session_state["step"] == "asked_good_news":
            if "yes" in user_text:
                session_state["step"] = "awaiting_news"
                return "Arre waah! Jaldi batao, main sun raha hu! 👂✨"
            if "no" in user_text or "rejection" in user_text:
                session_state["step"] = None
                return "Arre waah! Bina wajah khush hona toh legendary talent hai. 😂 Nazar na lage! 🧿"
            session_state["step"] = None
            return "Oye hoye! 🥳 Maza aa gaya sunke! Hamesha aise hi khush raho! 👏"
        if session_state["step"] == "awaiting_news":
            session_state["step"] = None
            return "Oye hoye! 🥳 Maza aa gaya sunke! Hamesha aise hi khush raho! 👏"

    if context == "sadness":
        if session_state["step"] is None:
            session_state["step"] = "asked_why"
            return "Oh no, yeh sunke bohot bura laga. 😔 **Kya tum share karna chahoge ki aisa kyun lag raha hai?** (Haan/Nahi)"
        if session_state["step"] == "asked_why":
            if "yes" in user_text:
                session_state["step"] = "awaiting_share"
                return "Main sun raha hu. Take your time aur batao kya hua."
            elif "no" in user_text or "rejection" in user_text:
                session_state["step"] = None
                return "Koi baat nahi. Jab tum ready hoge, main yahi rahunga. 🫂"
            else:
                session_state["step"] = "awaiting_share"
                return "Main sun raha hu. Dil halka karlo. 💙"
        if session_state["step"] == "awaiting_share":
            session_state["step"] = None
            return "Haan, main sun raha hu. It must be very difficult. **Kya tum is situation se nikalne ke liye kuch advice chahoge?** (Haan/Nahi)"

    if context == "demotivation":
        if "wajah" in user_text or "kyu" in user_text:
            session_state["step"] = "explained_reasons"
            return knowledge_base["demotivation"]["reasons"]
        if session_state["step"] is None:
            session_state["step"] = "asked_reason"
            return "Samajh sakta hu... 📉\n**Kya tum jan na chahte ho aisa kyu ho raha hai?** (Haan/Nahi)"
        if session_state["step"] == "asked_reason":
            if "yes" in user_text:
                session_state["step"] = "explained_reasons"
                return knowledge_base["demotivation"]["reasons"]
            elif "no" in user_text or "rejection" in user_text:
                session_state["step"] = "distraction_mode"
                return "Koi baat nahi! Mood lift karne ke liye **Music 🎵 ya Joke 😂** sunna pasand karoge?"
        if session_state["step"] == "explained_reasons":
            if "yes" in user_text or "how" in user_text:
                session_state["step"] = "gave_advice"
                return get_advice("demotivation")
            elif "no" in user_text or "rejection" in user_text:
                session_state["step"] = "distraction_mode"
                return "Koi baat nahi! Kabhi kabhi logic nahi, magic chahiye hota hai. ✨\n**Mood change karne ke liye Music 🎵 ya Joke 😂 sunna hai?**"
        if session_state["step"] == "distraction_mode" or session_state["step"] == "gave_advice":
             return "Batao, kuch sunna/dekhna hai ya abhi rehne dein? (Song/Joke/Kuch nahi)"

    if context == "sleep":
        if session_state["step"] is None:
             session_state["step"] = "asked_intro"
             return knowledge_base["sleep"]["intro"]
        if session_state["step"] == "asked_intro":
             if "yes" in user_text:
                 session_state["step"] = "showed_symptoms"
                 return knowledge_base["sleep"]["symptoms"]
             elif "no" in user_text:
                 session_state["step"] = None
                 return "Okay, tension mat lo. Shayad bas thakan hai. 🛌"
        if session_state["step"] == "showed_symptoms":
             if "yes" in user_text:
                 session_state["step"] = None
                 return get_advice("sleep")
             elif "no" in user_text:
                 session_state["step"] = None
                 return "Chalo, yeh achi baat hai! Iska matlab ye clinical Insomnia nahi hai. 🍃"

    # RISK CLAMP
    if risk == "CRITICAL":
        if context in ["happy", "demotivation", "love", "family", "career", "distress_menu", "sadness"]: 
            return "Main sun raha hu. **Aur batao?** 💙"
        return "Mujhe teri chinta ho rahi hai. Please promise kar tu kuch galat nahi karega. 🆘"
    
    return random.choice(knowledge_base["fallbacks"])

# --- 6. MAIN CHAT LOOP ---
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
        
        cleaned_text = clean_text(user_input)
        extract_details(user_input) 

        detected_context = get_context(cleaned_text)
        
        if session_state["step"] is None and session_state["last_context"] not in ["abuse"]:
            if detected_context != "general":
                active_context = detected_context
                session_state["last_context"] = active_context
            else:
                active_context = "general"
        else:
            if session_state["last_context"] in ["abuse", "demotivation", "sleep", "happy", "love", "family", "career", "distress_menu", "sadness"]:
                if detected_context == "general": active_context = session_state["last_context"]
                else: active_context = detected_context; session_state["last_context"] = active_context
            else:
                if detected_context != "general": session_state["last_context"] = detected_context
                active_context = session_state["last_context"]

        seq = tokenizer.texts_to_sequences([cleaned_text])
        padded = pad_sequences(seq, maxlen=20, padding='post')
        prediction = model.predict(padded, verbose=0)[0]
        ai_choice = np.argmax(prediction)
        
        risk_label = "NORMAL"
        if any(w in cleaned_text for w in ["suicide", "kill", "die", "marna", "khatam"]): 
            ai_choice = 2; risk_label = "CRITICAL"
        
        if active_context == "abuse" or ai_choice == 2: risk_label = "CRITICAL"
        elif ai_choice == 1: risk_label = "MODERATE"
        
        bot_reply = get_response(risk_label, active_context, cleaned_text)
        print(f"🤖 MindMate (Risk: {risk_label}): {bot_reply}")
        
        with open("chat_log.txt", "a", encoding="utf-8") as f:
            f.write(f"[{patient_name}]: {user_input}\n[MindMate]: {bot_reply} (Risk: {risk_label})\n" + "-"*20 + "\n")

    except Exception as e:
        print(f"⚠️ Error: {e}")