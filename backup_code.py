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

# --- HELPER: MEMORY MANAGER ---
def pick_reply(options, used_log):
    available = [r for r in options if r not in used_log]
    if not available:
        available = options
    selection = random.choice(available)
    used_log.append(selection)
    if len(used_log) > 20:
        used_log.pop(0)
    return selection

# --- HELPER: ACTION DETECTOR ---
def is_asking_for_solution(text):
    triggers = [
        # English
        "kya karu", "what to do", "solution", "upay", "tarika", "idea", "help", "madad", "guide", "batao", "steps", "kahan jaun", "kaise", "option",
        "suggestion", "advice", "tips", "overcome", "deal with", "handle", "fix", "yes", "haan", "bata", "tell me",
        # Hinglish
        "niklu", "theek", "bachu", "samadhan", "upay", "ilaaj", "solve", "khatam"
    ]
    return any(t in text for t in triggers)

# --- HELPER: SOLUTION BANK (The "How-To" Guide) ---
def get_specific_solution(context):
    
    # 1. ABUSE / SAFETY
    if context == "abuse":
        return "🛑 **Safety First:**\n1. **Distance:** Sabse pehle uss insaan se dur ho jao.\n2. **Reach Out:** Agar tum comfortable ho, toh 1091 (Women Helpline) call karo.\n3. **Speak Up:** Kisi trustable friend ya family member ko batao. Chup mat rehna."

    # 2. GRIEF / LOSS
    if context == "grief":
        return "🕯️ **Healing Steps:**\n1. **Express:** Rona aa raha hai toh ro lo, emotions ko dabaa mat.\n2. **Share:** Kisi close friend se unki baatein share karo, mann halka hoga.\n3. **Write:** Ek letter likho unke liye, jo tum unse kehna chahte the."

    # 3. RELATIONSHIP / BREAKUP
    if context == "relationship":
        return "💔 **Moving On:**\n1. **Detox:** Ex ko social media se mute/block kar do kuch time ke liye.\n2. **Vent:** Jo feel ho raha hai use likho aur phir faad do.\n3. **Distract:** Doston ke saath bahar jao ya koi nayi hobby pakdo."

    # 4. ACADEMIC / EXAMS
    if context == "study":
        return "📚 **Smart Study:**\n1. **Break it down:** Pura pahad mat dekh, bas agla 1 chapter khatam kar.\n2. **Pomodoro:** 25 min padh, 5 min break. Focus bana rahega.\n3. **Sleep:** Bina neend ke dimaag nahi chalega. Rest le."

    # 5. FINANCIAL / CAREER
    if context == "financial":
        return "💰 **Small Steps:**\n1. **List:** Ek paper pe likho ki kahan kahan paise bacha sakte ho.\n2. **Upskill:** Free courses dhundo jo job milne mein help karein.\n3. **Talk:** Agar college fees ka issue hai, toh admin se baat karke installments mango."

    # 6. BULLYING / SOCIAL
    if context == "social":
        return "🛡️ **Handling It:**\n1. **Ignore:** Bullies ko reaction mat do, wo wahi chahte hain.\n2. **Record:** Agar online hai toh screenshots lo proof ke liye.\n3. **Report:** Apne seniors ya kisi authority ko batao. Darna band kar."

    # 7. BODY IMAGE
    if context == "self_image":
        return "🪞 **Self-Care:**\n1. **Filter:** Social media pe un logon ko unfollow kar jo tujhe bura feel karate hain.\n2. **Health:** Focus iss pe kar ki body healthy ho, looks secondary hain.\n3. **Kindness:** Khud se waise baat kar jaise apne best friend se karega."

    # 8. ANXIETY
    if context == "anxiety":
        return "🧘 **Grounding:**\n1. **5-4-3-2-1:** 5 cheezein dekh, 4 touch kar, 3 sunn, 2 smell kar, 1 taste kar.\n2. **Cold Water:** Mooh pe thanda paani maar, shock se panic ruk jayega.\n3. **Breathe:** Lambi saans le... aur dhire dhire chod."

    # 9. SLEEP
    if context == "sleep":
        return "😴 **Sleep Hygiene:**\n1. **No Screens:** Sone se 30 min pehle phone side rakh de.\n2. **Environment:** Room thanda aur andhera rakh.\n3. **Relax:** 4-7-8 Breathing technique try kar."

    # 10. HOMESICKNESS
    if context == "homesick":
        return "🏠 **Connection:**\n1. **Call:** Ghar pe video call kar, unki awaaz sunke acha lagega.\n2. **Comfort Food:** Kuch aisa kha jo ghar ki yaad dilaye.\n3. **Routine:** Hostel mein naye dost bana taaki akela na lage."

    # 11. LONELINESS
    if context == "lonely":
        return "🤝 **Reconnecting:**\n1. **Initiate:** Kisi purane dost ko bas 'Hi' bhejo.\n2. **Go Out:** Room mein mat baith, library ya park chala ja.\n3. **Listen:** Music sunn ya koi podcast laga, silence ko bhar de."

    return "✅ **One Step:**\n1. Ek gehri saans le.\n2. Pani pi.\n3. Bas agle 1 ghante ka plan bana, zyada dur ka mat soch."

# --- 1. THE TRANSLATOR ---
def clean_text(text):
    text = str(text).lower()
    slang_dict = {
        "breakup": "heartbroken depressed",
        "thanks": "feeling great", "thank you": "feeling great",
        "sudhar": "feeling great", "better": "feeling great",
        "insomnia": "tired", "neend nahi aa rahi": "tired", "so nahi pa raha": "tired",
        "sleepless": "tired", "jagah hua": "tired",
        "panic attack": "scared", "ghabrahat": "anxious", "bechaini": "anxious",
        "dhak dhak": "anxious", "heartbeat fast": "anxious", "restless": "anxious",
        "depression": "depressed", "mood off": "depressed", "udaasi": "depressed",
        "empty inside": "lonely", "khali pan": "lonely", "sunn": "empty",
        "fatigue": "tired", "thakan": "tired", "kamzori": "tired", "body pain": "pain",
        "hollow": "lonely", 
        "nahi ho rahi": "stress", "nahi ho raha": "stress",
        "padhai nahi": "exam stress", "focus nahi": "stress",
        "fail": "stress", "marks kam": "sad",
        "man nahi lag raha": "depressed", "mann nahi lag raha": "depressed",
        "backlog": "stress", "drop year": "stress",
        "idk anymore": "i feel lost", "idk": "i do not know", "af": "very", 
        "kms": "kill myself", "nvm": "never mind",
        "phat rahi hai": "i am depressed", "phat rahi": "depressed", "tension": "stress", 
        "jhand": "bad",
        "i am fine": "i am feeling great", "im fine": "i am feeling great", 
        "fine": "great", "good": "great",
        "achha feel nahi": "i am sad", "accha feel nahi": "i am sad", 
        "feel nahi": "sad", "mann nahi": "sad",
        "bahtar": "feeling great", "behtar": "feeling great", 
        "pahle sa bahtar": "feeling great", "sahi": "good", "mast": "feeling awesome"
    }
    for slang, full_form in slang_dict.items():
        if slang in text:
            text = text.replace(slang, full_form)
    return text

# --- 2. THE CONTEXT DETECTOR ---
def get_context(text):
    # 0. ABUSE / SAFETY
    if any(w in text for w in ["molest", "rape", "abuse", "touch", "bad touch", "ganda", "zabardasti", "force", "chedkhani", "harass", "assault", "misbehave", "gandi", "safe", "uncle", "relative", "dirty", "galti"]):
        return "abuse"
    # 1. GRIEF
    if any(w in text for w in ["death", "dead", "die", "mar gaye", "guzar", "expire", "loss", "nahi rahe", "without him", "without her", "passed away"]):
        return "grief"
    # 2. HOMESICKNESS
    if any(w in text for w in ["yaad", "miss", "dur", "hostel", "ghar jana", "wapas aana", "home", "akele"]):
        return "homesick"
    # 3. ACADEMIC
    if any(w in text for w in ["exam", "study", "padhai", "result", "fail", "marks", "job", "career", "placement", "syllabus", "book", "chapter", "focus", "concentrate", "adhura", "degree", "backlog"]):
        return "study"
    # 4. FINANCIAL
    if any(w in text for w in ["money", "paise", "loan", "karz", "debt", "job", "naukri", "salary", "broke", "gareeb", "financial", "udhaar", "scholarship"]):
        return "financial"
    # 5. BULLYING
    if any(w in text for w in ["bully", "ragging", "tease", "mazak", "shame", "log kya kahenge", "izzat", "rumor", "badnaam", "troll", "ignore"]):
        return "social"
    # 6. SELF-IMAGE
    if any(w in text for w in ["ugly", "mota", "moti", "kala", "kali", "looks", "body", "fat", "skinny", "shakal", "dark", "height", "worthless", "useless", "burden", "bojh"]):
        return "self_image"
    # 7. HEALTH / SLEEP
    if any(w in text for w in ["neend", "sleep", "insomnia", "so nahi", "tired", "thakan", "body", "aakh", "sar dard", "headache"]):
        return "sleep"
    # 8. ANXIETY
    if any(w in text for w in ["ghabrahat", "anxious", "panic", "darr", "scared", "phat", "bechain", "heartbeat", "saans", "kaanp", "trauma"]):
        return "anxiety"
    # 9. RELATIONSHIPS
    if any(w in text for w in ["breakup", "ex", "girlfriend", "boyfriend", "bf", "gf", "dhoka", "cheat", "pyar", "love", "relationship", "dil", "toda"]):
        return "relationship"
    # 10. FAMILY
    if any(w in text for w in ["papa", "mummy", "parents", "ghar", "mom", "dad", "family", "ladai", "daant", "shadi"]):
        return "family"
    # 11. LONELINESS
    if any(w in text for w in ["akela", "lonely", "empty", "dost", "koi nahi", "alone", "suna"]):
        return "lonely"
    return "general"

# --- 3. THE PSYCHOLOGIST (Engaging & Safe) ---
def get_response(index, context, used_log):
    
    # --- PRIORITY 0: ABUSE / SAFETY ---
    # The goal here is to be a Safe Soul: Validate -> Support -> Engage
    if context == "abuse":
        return pick_reply([
            "I am so sorry this happened. Yeh tumhari galti nahi hai. Main sun raha hu. Kya tum abhi safe jagah pe ho? 🛑",
            "Yeh bohot brave hai ki tumne share kiya. Main tumhare saath hu. Kya tum iske baare mein aur baat karna chahti ho? 🤝",
            "Yeh sunke mujhe dukh hua. Please khud ko blame mat karna. Kya main tumhe safety ke kuch suggestions du? 🛡️",
            "You are not alone in this. Main hu na. Kya tum kisi friend ya family member ke paas ho abhi? 💙"
        ], used_log)

    # --- PRIORITY 1: CONTEXT SPECIFIC ---
    if index == 1 or context in ["grief", "homesick", "financial", "social", "self_image"]: 
        
        if context == "grief":
            return pick_reply([
                "I am so sorry for your loss. Unki yaadein hamesha rahengi. Kya tum unke baare mein kuch share karna chahoge? 🕯️",
                "Yeh waqt mushkil hai, par tum akele nahi ho. Rona normal hai. Do you want to talk more about how you feel? ❤️‍🩹",
                "Main samajh sakta hu yeh kitna heavy feel ho raha hoga. Take your time. Main yahin hu sunne ke liye. 🫂"
            ], used_log)

        if context == "homesick":
            return pick_reply([
                "Ghar ki yaad aa rahi hai? Hostel life tough hoti hai. Last time ghar kab baat ki thi? 📞",
                "Family se dur rehna easy nahi hai. Kya tumhe kuch specific cheez miss ho rahi hai, jaise ghar ka khana? 🏠",
                "Udaas mat ho, ye feeling temporary hai. Kya tumne aaj kisi dost se baat ki? 🚆"
            ], used_log)

        if context == "financial":
            return pick_reply([
                "Paise ki tension dimag kharab karti hai. Par tu talented hai, rasta nikal aayega. Kya main kuch saving tips du? 💸",
                "Career ka stress mat le. Har cheez ka waqt hota hai. Kya tumhe kuch specific job advice chahiye? 💼"
            ], used_log)

        if context == "social":
            return pick_reply([
                "'Log kya kahenge' soch kar jeena chhod dega kya? Teri life teri hai. Do you want tips to handle them? 🙉",
                "Bullying se dil dukhta hai, I know. Par tu unse strong hai. Kya tu kisi se share kar sakta hai college mein? 💪"
            ], used_log)

        if context == "self_image":
            return pick_reply([
                "Tu kisi pe bojh nahi hai. Yeh tera dimag tujhe jhoot bol raha hai. You matter. Kya hua, kisi ne kuch kaha? 💎",
                "Looks se teri value kam nahi hoti. Tu unique hai. Khud ko thoda pyaar de aaj, okay? 🌟"
            ], used_log)

        if context == "study":
            return pick_reply([
                "Syllabus dekh ke darr lag raha hai? Stress mat le. Kya hum chote goals se shuru karein? 📚",
                "Burnout ho raha hai shayad. Thoda break le le? Kya main kuch study hacks batau? 💪",
                "Fail hone ka darr sabko lagta hai. Par tu koshish kar raha hai, wahi badi baat hai. Want some motivation? 🌟"
            ], used_log)
        
        if context == "sleep":
            return pick_reply([
                "Neend nahi aa rahi? Dimag mein bahut kuch chal raha hai kya? 😴",
                "Overthinking band kar aur let ja. Kya main tumhe ek breathing technique batau sone ke liye? 🌙"
            ], used_log)
            
        if context == "anxiety":
            return pick_reply([
                "Hey, saans le. (Breathe in... Breathe out). Main yahin hu. Kya abhi thoda better feel ho raha hai? 🌬️",
                "Darr mat. Yeh feeling chali jayegi. Kya tumne paani piya? 🧘",
                "Abhi future ka mat soch. Bas abhi, iss pal mein wapas aa ja. Do you want a distraction? 💧"
            ], used_log)
            
        if context == "relationship":
            return pick_reply([
                "Dil tootna sabse ganda dard hai. Rona hai toh ro le. Main sun raha hu. Kya hua tha exactly? 💔",
                "Woh insaan chala gaya, par teri value kam nahi hui. Khud ko blame mat kar. Want to vent about it? ❤️‍🩹"
            ], used_log)
            
        if context == "family":
            return pick_reply([
                "Ghar ke kalesh dimag kharab kar dete hain. Tu bas shant reh. Kya abhi mahaul thanda hai wahan? 🏠",
                "Parents kabhi kabhi nahi samajhte. Dil pe mat le. Kya tum thodi der bahar ja sakte ho? 🧘‍♂️"
            ], used_log)
        
        if context == "lonely":
             return pick_reply([
                "Akela feel kar raha hai? Kabhi kabhi sabko hota hai. Kya tera koi dost hai jisse baat kar sake? 📞",
                "Main hu na. Tu akela nahi hai. Bata kya chal raha hai dimag mein? 🫂"
            ], used_log)

        # Fallback
        return pick_reply([
            "Awaaz mein thakan lag rahi hai. Sab thik nahi hai na? Main sun raha hu, batao. 💙",
            "Bhojh utha ke mat chal. Mann halka karle. Kya pareshan kar raha hai? 🫂",
            "Take your time. Main yahi hu. Do you want to talk about it? 🍃"
        ], used_log)

    # --- PRIORITY 2: CRITICAL RISK ---
    if index == 2: 
        return pick_reply([
            "Dekh, problems badi ho sakti hain, par teri life se badi nahi. Please galat mat soch. Kya main madad karu? 🛑",
            "Mujhe teri chinta ho rahi hai. Please promise kar tu kuch galat nahi karega. Kya tum kisi ke saath ho abhi? 🆘"
        ], used_log)

    # --- HAPPY / NORMAL ---
    if index == 0: 
        return pick_reply([
            "Glad I could help. Apna khayal rakhna. Aur kuch chal raha hai dimaag mein? ✨",
            "Anytime! Remember, one step at a time. Aaj ka kya plan hai? 💙",
            "Good vibes only! Yeh attitude banaye rakhna. Keep smiling! 😄"
        ], used_log)

# --- 4. MAIN CHAT LOOP ---
print("\n" + "="*50)
print("       🎓 MINDMATE AI: STUDENT COMPANION       ")
print("="*50)

patient_name = input("Enter Patient Name: ")
start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

used_responses = []
last_context = "general"

with open("chat_log.txt", "a", encoding="utf-8") as f:
    f.write(f"\n{'='*30}\n📂 NEW SESSION\n👤 Patient: {patient_name}\n🕒 Time:    {start_time}\n{'='*30}\n")

print(f"\n👋 Hello {patient_name}, I am MindMate. Type 'quit' to exit.")

while True:
    try:
        user_input = input("\n👤 You: ")
        if user_input.lower() == 'quit':
            print("\n👋 Take care! Exiting...")
            break
        
        cleaned = clean_text(user_input)
        
        # 1. Get Context
        detected_context = get_context(cleaned)
        
        # 2. Sticky Memory Logic
        if detected_context in ["general", "anxiety"] and last_context not in ["general", "anxiety"]:
            final_context = last_context
        else:
            final_context = detected_context
            
        if detected_context != "general":
            last_context = detected_context

        # 3. Check for Solution Ask
        if is_asking_for_solution(cleaned):
            bot_reply = get_specific_solution(final_context)
            risk_label = "ADVICE"
        else:
            # AI Logic
            seq = tokenizer.texts_to_sequences([cleaned])
            padded = pad_sequences(seq, maxlen=20, padding='post')
            prediction = model.predict(padded, verbose=0)[0]
            ai_choice = np.argmax(prediction)
            
            final_choice = ai_choice
            risk_label = "LOW"
            
            sad_keywords = ["sad", "lonely", "depressed", "stress", "anxiety", "cry", "pain", "scared", "fear", "lost", "akela", "udaas", "bekar", "matlab nahi", "thak", "kuch nahi", "nahi rehna", "jhand", "fail", "sylabus", "tension", "bura", "worst", "hate", "adhura"]
            danger_keywords = ["kill", "die", "suicide", "end it", "never wake up", "disappear", "end my life", "marna", "mar jaunga", "mar", "zinda nahi", "suicide", "kabhi na uthu", "na uthu", "hamesha ke liye so", "gayab", "zindagi khatam", "sab khatam", "jeena khatam"]

            if any(w in cleaned for w in danger_keywords):
                final_choice = 2
                risk_label = "CRITICAL"
            elif final_choice == 0 and any(w in cleaned for w in sad_keywords):
                final_choice = 1
                risk_label = "MODERATE"
                
            if final_choice == 0 and risk_label == "LOW": risk_label = "NORMAL"
            if final_choice == 1 and risk_label == "LOW": risk_label = "MODERATE"
            if final_choice == 2: risk_label = "CRITICAL"

            bot_reply = get_response(final_choice, final_context, used_responses)
        
        print(f"🤖 MindMate (Risk: {risk_label}): {bot_reply}")
        
        with open("chat_log.txt", "a", encoding="utf-8") as f:
            f.write(f"[{patient_name}]: {user_input}\n")
            f.write(f"[MindMate]: {bot_reply} (Risk: {risk_label})\n")
            f.write("-" * 20 + "\n")

    except Exception as e:
        print(f"⚠️ Error: {e}")