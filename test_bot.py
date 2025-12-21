import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os
import random
import datetime
import re
import google.generativeai as genai

# --- SYSTEM SETUP ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ==============================================================================
# 🔑 API CONFIGURATION
# ==============================================================================
GOOGLE_API_KEY = "AIzaSyCvBe2rmyKNLHEuUkE3q1WyE7twLIKRrgs" # <--- KEEP YOUR KEY HERE

API_ACTIVE = False
gen_model = None

try:
    genai.configure(api_key=GOOGLE_API_KEY)
    # AUTO-DISCOVER MODEL
    available_models = []
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                available_models.append(m.name)
    except: pass

    # Priority list
    priority = ['models/gemini-1.5-flash', 'models/gemini-1.5-flash-latest', 'models/gemini-pro', 'gemini-1.5-flash']
    selected = next((m for m in priority if m in available_models), available_models[0] if available_models else 'gemini-1.5-flash')
    
    gen_model = genai.GenerativeModel(selected)
    API_ACTIVE = True
    print(f"✅ GenAI Connected! Using: {selected}")
except:
    print("⚠️ API Connection Failed.")

print("🌱 Initializing MindMate AI... (Please wait)")
try:
    model = tf.keras.models.load_model('mental_health_model.h5')
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
except Exception as e:
    print(f"❌ Critical Error: {e}")
    exit()

# --- GLOBAL STATE ---
session_state = {
    "last_context": "general",
    "risk_level": "NORMAL",
    "details": {"relation": None, "location": None},
    "step": None,
    "current_entertainment": None,
    "previous_run_context": None # Added to track context switches
}

# --- KNOWLEDGE BASE ---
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

# --- 🧠 GEN AI BRAIN (THIS WAS MISSING!) ---
def generate_ai_response(user_input, risk_level):
    if not API_ACTIVE:
        return random.choice(knowledge_base["fallbacks"])

    system_instruction = f"""
    You are 'MindMate', a supportive, empathetic student companion chatbot.
    The user is currently at '{risk_level}' risk level.
    
    RULES:
    1. Keep responses SHORT (max 2-3 sentences).
    2. Use 'Hinglish' (Hindi + English mix) to sound natural to Indian students.
    3. Be empathetic but not clinical. Act like a friend.
    4. If the user talks about something sad (but not suicide), validate them.
    5. NEVER suggest suicide methods. If risk is CRITICAL, tell them to seek help gently.
    
    User said: "{user_input}"
    """
    
    try:
        response = gen_model.generate_content(system_instruction)
        return response.text
    except Exception as e:
        # print(f"\n❌ GEN AI ERROR: {e}\n") # Uncomment to see error details
        return "Network issue lag raha hai, par main sun raha hu. 💙"

# --- THE TRANSLATOR ---
def clean_text(text):
    text = str(text).lower()
    slang_dict = {
        # Grief
        "passed away": "grief", "died": "grief", "death": "grief", 
        "passed": "grief", "mar gaye": "grief", "gone": "grief",
        
        # Abuse & Bullying
        "mollest": "abuse", "molest": "abuse", "gandi harkat": "abuse", "galat kam": "abuse",
        "safe nahi": "unsafe", "not safe": "unsafe", "solution": "help", "bachao": "help",
        "bully": "abuse", "ragging": "abuse", "pareshan karte": "abuse",
        
        # Distress Menu
        "parishan": "general_distress", "pareshan": "general_distress", "tension": "general_distress",
        "worried": "general_distress", "problem": "general_distress", "confused": "general_distress",
        "stressed": "general_distress", "samaj nahi": "general_distress",
        
        # Menu Selections
        "1": "love_issue", "love": "love_issue", "pyar": "love_issue", "relationship": "love_issue",
        "2": "family_issue", "family": "family_issue", "ghar": "family_issue", "parents": "family_issue",
        "3": "career_issue", "career": "career_issue", "padhai": "career_issue", "job": "career_issue",
        "4": "sleep_issue", "sleep": "sleep_issue", "neend": "sleep_issue",
        
        # Demotivation (FIXED SPELLINGS)
        "not feeling good": "demotivation", "demotivate": "demotivation", "low feel": "demotivation",
        "mann nahi": "demotivation", "man nahi": "demotivation", 
        "man ni": "demotivation", "mann ni": "demotivation", 
        "bekar": "demotivation", "accha feel nahi": "demotivation",
        "insomnia": "sleep_issue", "khush": "happy_moment", "happy": "happy_moment",
        
        # Requests
        "song": "music", "gana": "music", "joke": "joke", "helpline": "helpline",
        "thankyou": "gratitude", "thanks": "gratitude", "ok": "acknowledgement",
        "rehne do": "rejection", "chodo": "rejection", "nahi chahiye": "rejection",
        "haan": "yes", "han": "yes", "yup": "yes", "ji": "yes",
        "na": "no", "nahi": "no", "nope": "no"
    }
    for slang, full_form in slang_dict.items():
        pattern = r'\b' + re.escape(slang) + r'\b'
        text = re.sub(pattern, full_form, text)
    return text

# --- EXTRACTOR & CONTEXT ---
def extract_details(text):
    text = text.lower()
    relations = ["uncle", "mama", "chacha", "bhai", "cousin", "friend", "dost", "neighbor", "father", "papa"]
    for r in relations:
        if r in text: session_state["details"]["relation"] = r

def get_context(text):
    if any(w in text for w in ["abuse", "molest", "zabardasti", "gandi", "touch", "rape", "unsafe", "bully", "ragging"]): return "abuse"
    if any(w in text for w in ["grief", "mar gaye", "death", "expire"]): return "grief"
    if any(w in text for w in ["career_issue", "exam", "study", "padhai", "fail"]): return "career"
    if any(w in text for w in ["neend", "sleep", "thakan", "insomnia", "sleep_issue"]): return "sleep"
    if any(w in text for w in ["demotivation", "low", "sad", "mann", "man", "worthless"]): return "demotivation"
    if any(w in text for w in ["happy_moment", "enjoy"]): return "happy"
    if any(w in text for w in ["general_distress"]): return "distress_menu" 
    return "general"

# --- ADVISOR & HELPER ---
def get_advice(context):
    if context == "abuse": return "🛡️ **SAFETY PLAN:**\n1. **Ignore & Walk Away.**\n2. **Report to Teacher/Parents.**\n3. **Call 1098 (Childline).**"
    if context == "sleep": return "😴 **Sleep Solution:**\n1. **4-7-8 Breathing Rule.**\n2. **No Screens** before bed."
    if context == "demotivation": return "💪 **Solution:**\n1. **Small Wins.**\n2. **Touch Grass.**\n3. **Socialize.**"
    if context == "career": return "📚 **Study Tip:** Pomodoro technique try karo (25 min padhai, 5 min break)."
    return "💙 Suggestion: Deep breathe. Drink water."

def get_entertainment(category):
    session_state["current_entertainment"] = category
    session_state["step"] = None
    content = random.choice(knowledge_base["entertainment"][category + "s"])
    return f"{content}\n\n👉 **Kaisa laga? Ek aur {category} chahiye?** (Haan/Nahi)"

# --- 5. THE HYBRID PSYCHOLOGIST ---
def get_response(risk, context, user_text, original_input):
    
    # === LAYER 1: STRICT RULES ===
    
    if context == "abuse":
        if any(t in user_text for t in ["unsafe", "not safe", "no"]) and "demotivation" not in user_text: 
            return get_advice("abuse")
            
        if "helpline" in user_text: return "📞 **Helpline:** 100, 1091. Call karo! 🛡️"
        
        if session_state["step"] == "safety_check":
            if "yes" in user_text:
                session_state["step"] = "details_check"
                return "Shukar hai ki tum safe ho. 💙\n**Details share karni hai ya Helpline chahiye?**"
            elif "no" in user_text: return get_advice("abuse")
        
        session_state["step"] = "safety_check"
        return "I believe you. Yeh sunna painful hai. **Kya tu abhi safe jagah par hai?** 🛑"

    if context == "grief":
        return "I am so sorry for your loss. 💔\nYeh sunke bohot dukh hua. Please apna khayal rakhna. Main yahi hu. 🕊️"

    # ENTERTAINMENT
    ent_map = {"joke": "joke", "music": "song", "movie": "movie"}
    for k, v in ent_map.items():
        if k in user_text: return get_entertainment(v)
    if "more" in user_text or ("yes" in user_text and session_state["current_entertainment"]):
        return get_entertainment(session_state["current_entertainment"])

    if any(t in user_text for t in ["how", "kasa", "karu", "solution", "help", "tips"]): return get_advice(context)

    # CLOSING
    is_closing = any(t in user_text for t in ["gratitude", "acknowledgement", "thank"])
    has_no = re.search(r'\bno\b', user_text) is not None
    is_rejection = (has_no or "rejection" in user_text) and session_state["step"] is None
    
    if is_closing or is_rejection:
        session_state["step"] = None 
        session_state["current_entertainment"] = None
        if context == "happy": return "Hamesha aise hi khush raho! ✨"
        return "Theek hai. Take care! ✨"

    # === LAYER 2: RULE-BASED FLOWS ===
    if context == "distress_menu":
        return "Main samajh sakta hu... **Kya pareshani hai?** 👇\n1. 💔 Love\n2. 🏠 Family\n3. 📚 Career\n4. 😴 Sleep"

    if context == "happy":
        if session_state["step"] is None:
            session_state["step"] = "asked_good_news"
            return "Sunke bohot accha laga! 🎉 **Batao, aaj kya special hua?**"
        if session_state["step"] == "asked_good_news":
            session_state["step"] = "awaiting_news"
            if "no" in user_text: 
                session_state["step"] = None
                return "Arre waah! Bina wajah khush hona toh legendary talent hai. 😂"
            return "Arre waah! Jaldi batao, main sun raha hu! 👂✨"
        if session_state["step"] == "awaiting_news":
            session_state["step"] = None
            return "Oye hoye! 🥳 Maza aa gaya sunke! Hamesha aise hi khush raho! 👏"

    if context == "demotivation":
        if session_state["step"] is None:
            session_state["step"] = "asked_reason"
            return "Samajh sakta hu... 📉\n**Scientific reasons jan ne hain?** (Haan/Nahi)"
        if session_state["step"] == "asked_reason":
            if "yes" in user_text:
                session_state["step"] = "explained_reasons"
                return knowledge_base["demotivation"]["reasons"]
            elif "no" in user_text:
                session_state["step"] = "distraction_mode"
                return "Koi baat nahi! Kabhi kabhi logic nahi, magic chahiye hota hai. ✨\n**Mood change karne ke liye Music 🎵 ya Joke 😂 sunna hai?**"
        if session_state["step"] == "explained_reasons":
            if "yes" in user_text: return get_advice("demotivation")
            elif "no" in user_text: 
                session_state["step"] = "distraction_mode"
                return "Koi baat nahi. **Music 🎵 ya Joke 😂?**"
        # Entertainment fallback loop
        if session_state["step"] == "distraction_mode":
             return "Batao, kuch sunna/dekhna hai ya abhi rehne dein? (Song/Joke/Kuch nahi)"

    if context == "sleep":
        if session_state["step"] is None:
             session_state["step"] = "asked_intro"
             return knowledge_base["sleep"]["intro"]
        if session_state["step"] == "asked_intro":
             if "yes" in user_text: return knowledge_base["sleep"]["symptoms"]
             elif "no" in user_text: 
                 session_state["step"] = None
                 return "Okay, tension mat lo. 🛌"

    # === LAYER 3: GENERATIVE AI FALLBACK ===
    return generate_ai_response(original_input, risk)

# --- 6. MAIN CHAT LOOP ---
print("\n" + "="*50)
print("       🎓 MINDMATE AI: STUDENT COMPANION       ")
print("="*50)

patient_name = input("Enter Patient Name: ")
with open("chat_log.txt", "a", encoding="utf-8") as f:
    f.write(f"\n{'='*30}\n📂 NEW SESSION: {patient_name}\n{'='*30}\n")

print(f"\n👋 Hello {patient_name}, I am MindMate. (Type 'quit' to exit)")

while True:
    try:
        user_input = input("\n👤 You: ")
        if user_input.lower() == 'quit': break
        
        cleaned_text = clean_text(user_input)
        extract_details(user_input) 
        detected_context = get_context(cleaned_text)
        
        # --- FIXED CONTEXT SWITCHING LOGIC ---
        if detected_context != "general":
            active_context = detected_context
            session_state["last_context"] = active_context
            if active_context != session_state.get("previous_run_context"): 
                session_state["step"] = None
        else:
            if session_state["last_context"] in ["abuse", "demotivation", "sleep", "happy", "distress_menu", "grief"]:
                active_context = session_state["last_context"]
            else:
                active_context = "general"
        
        session_state["previous_run_context"] = active_context

        seq = tokenizer.texts_to_sequences([cleaned_text])
        padded = pad_sequences(seq, maxlen=20, padding='post')
        prediction = model.predict(padded, verbose=0)[0]
        ai_choice = np.argmax(prediction)
        
        risk_label = "NORMAL"
        if any(w in cleaned_text for w in ["suicide", "kill", "die", "marna"]): risk_label = "CRITICAL"
        if active_context == "abuse": risk_label = "CRITICAL"
        
        bot_reply = get_response(risk_label, active_context, cleaned_text, user_input)
        
        print(f"🤖 MindMate (Risk: {risk_label}): {bot_reply}")
        
    except Exception as e:
        print(f"⚠️ Error: {e}")