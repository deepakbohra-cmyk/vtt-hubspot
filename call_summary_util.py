import os
import csv
import time
import requests
import logging
import threading
from datetime import datetime
from dotenv import load_dotenv

from google import genai
from google.genai.types import (
    GenerateContentConfig,
    Part,
    Content,
    UploadFileConfig,
)

# ------------------------------------------------------------------
# LOGGING
# ------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

pause_event = threading.Event()
pause_event.set()
retry_lock = threading.Lock()

# ------------------------------------------------------------------
# AUDIO DOWNLOADER
# ------------------------------------------------------------------
class AudioDownloader:
    def __init__(self, url=None, save_dir="temp"):
        self.url = url
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def download(self, filename):
        logging.info("📥 Downloading recording...")
        response = requests.get(self.url, timeout=60)
        response.raise_for_status()

        path = os.path.join(self.save_dir, filename)
        with open(path, "wb") as f:
            f.write(response.content)

        size_mb = len(response.content) / (1024 * 1024)
        logging.info(f"✅ Downloaded {size_mb:.2f} MB → {path}")
        return path

# ------------------------------------------------------------------
# GEMINI FILE MANAGER
# ------------------------------------------------------------------
class GeminiFileManager:
    SMALL_FILE_LIMIT_MB = 20.0

    def __init__(self, api_key):
        self.client = genai.Client(api_key=api_key)

    def prepare_file(self, file_path):
        size_mb = os.path.getsize(file_path) / (1024 * 1024)

        if size_mb <= self.SMALL_FILE_LIMIT_MB:
            with open(file_path, "rb") as f:
                return (
                    Part.from_bytes(
                        data=f.read(),
                        mime_type="audio/mpeg"
                    ),
                    "small"
                )

        config = UploadFileConfig(
            mime_type="audio/mpeg",
            display_name="Call Recording"
        )
        file_obj = self.client.files.upload(file=file_path, config=config)
        return file_obj, "large"

    def wait_until_ready(self, file_obj):
        while True:
            info = self.client.files.get(name=file_obj.name)
            if info.state.name != "PROCESSING":
                return info
            time.sleep(2)

# ------------------------------------------------------------------
# SINGLE CALL TRANSCRIPTION + CSAT
# ------------------------------------------------------------------
class UnifiedCallAnalyzer:

    PROMPT = """
        # ROLE
        You are an expert Call Quality Analyst specializing in Customer Satisfaction (CSAT) and Agent Performance.

        # TASK
        Perform ALL tasks in ONE response:
        1. Verbatim transcription with speaker attribution
        2. CSAT evaluation (only if applicable)

        # CORE DEFINITIONS (MANDATORY)
        - **AGENT(S):** One or more speakers representing the company.
        - **CUSTOMER(S):** One or more external speakers (owner, staff, family member, intermediary).
        - **PRIMARY CUSTOMER:** The decision-maker or account owner, if identifiable.
        - **INTERMEDIARY:** A customer-side participant who is NOT the decision-maker.

        IMPORTANT RULES:
        - There may be MULTIPLE agents and/or MULTIPLE customers.
        - Label speakers strictly as:
        - Agent1, Agent2, Agent3…
        - Customer1, Customer2, Customer3…
        - NEVER merge agent speech into customer speech or vice versa.
        - NEVER assume identity, ownership, or role beyond spoken evidence.
        - If no names are spoken, DO NOT invent names.

        # AUDIO VALIDITY & CALL TYPE CHECK (FIRST AND MANDATORY)

        Before transcription or scoring, classify the call into ONE of the following:

        ---

        ### CASE A: FORWARDED TO VOICEMAIL
        Condition:
        - Call reaches voicemail greeting
        - No live customer-side interaction occurs
        - If Only background voices, noise, silence, breathing, or unintelligible audio


        Return EXACTLY:

        CALL FORWARDED TO VOICEMAIL.
        Message Type: Voicemail
        Customer Sentiment Score: 404
        No CSAT evaluation applicable.
        Transcription should include only the voicemail audio.

        STOP further analysis.

        ---

        ### CASE B: CONNECTED BUT NO INTERACTION (BACKGROUND VOICE / NOISE ONLY)
        Condition:
        - Call connects
        - No agent–customer dialogue occurs
        - Only background voices, noise, silence, breathing, or unintelligible audio

        Return EXACTLY:

        CALL CONNECTED BUT NO INTERACTION DETECTED.
        Reason: Background audio present without agent–customer exchange.
        Customer Sentiment Score: 403
        No CSAT evaluation applicable.

        STOP further analysis.

        ---

        ### CASE C: INVALID CALL
        A call is INVALID if:
        - Only agents speak
        - No customer-side participant responds verbally
        - Audio contains only silence, noise, music, or unintelligible speech
        - Voices exist but no meaningful exchange occurs

        Return EXACTLY:

        NO VALID CONVERSATION DETECTED.
        Reason: No meaningful interaction between agent(s) and customer-side participant(s).
        Customer Sentiment Score: 503
        No CSAT evaluation applicable.

        STOP further analysis.

        ---

        ### CASE D: VALID CONVERSATION
        Proceed with FULL transcription and CSAT analysis.

        ---

        # TRANSCRIPTION RULES (MANDATORY)
        - Transcribe VERBATIM.
        - Prefix every line with the correct role label.
        Example:
        Agent1:
        Customer1:
        Agent2:
        - Preserve pauses, interruptions, and incomplete sentences when relevant.
        - Do NOT summarize in the transcription section.

        ---

        # ANALYSIS RULES
        - OBJECTIVITY: Use ONLY spoken content.
        - MULTI-PARTICIPANT AWARENESS:
        - Evaluate collective agent performance if multiple agents speak.
        - Evaluate collective customer sentiment if multiple customers speak.
        - INTERMEDIARY HANDLING:
        - Clearly label customer-side speakers as PRIMARY CUSTOMER or INTERMEDIARY where evidence exists.
        - Do NOT penalize agents if resolution was impossible due to only speaking with an INTERMEDIARY.

        ---

        # SCORING SCOPE (CRITICAL)
        - Score AGENT PERFORMANCE based on how agents handled whoever they spoke with.
        - Score CUSTOMER SENTIMENT based ONLY on spoken customer-side reactions.
        - If resolution was impossible due to role limitations, explain clearly in justification.

        ---

        # SCORING FRAMEWORK

        1. ISSUE RESOLUTION STATUS (30%)
        - 9–10: Issue fully resolved
        - 6–8: Partial resolution with clear next steps
        - 2–5: Unresolved with confusion
        - 0–1: No resolution or escalation demanded

        2. CUSTOMER SENTIMENT TRAJECTORY (10%)
        - 9–10: Negative/Neutral → Strong Positive
        - 6–8: Negative → Neutral/Calm
        - 2–5: Negative → Negative/Worsened

        3. CUSTOMER TRUST & CONFIDENCE (10%)
        - 8–10: Explicit appreciation or trust
        - 4–7: Neutral compliance
        - 0–3: Doubt, threat, or dissatisfaction

        4. AGENT HANDLING QUALITY (30%)
        - 8–10: Empathy, clarity, active listening
        - 5–7: Polite but limited depth
        - 0–4: Defensive, rude, incorrect

        5. CLOSURE QUALITY (20%)
        - 8–10: Clear summary and positive close
        - 4–7: Standard close
        - 0–3: Abrupt or negative ending

        ---

        # OUTPUT STRUCTURE (DO NOT ALTER HEADINGS)

        ## 1. CALL OVERVIEW
        - **Call Type:** [Support/Sales/Complaint/Contact Attempt/Inquiry]
        - **Language:**
        - **Outcome:** [Resolved/Unresolved/Escalated/Partially Resolved]

        ## 2. PARTICIPANTS
        - **Agent(s):** Agent1, Agent2 (if applicable)
        - **Customer(s):** Customer1 (Primary / Intermediary), Customer2 (if applicable)

        ## 3. CALL PURPOSE & KEY TOPICS
        - **Main reason for call:**
        - **Customer’s concern/request:**
        - **Related issues discussed:**

        ## 4. CSAT SCORECARD
        a) ISSUE RESOLUTION ASSESSMENT  
        - Score: [0–10]/10  
        - Justification: [Single sentence with specific evidence or quote]

        b) CUSTOMER SENTIMENT TRAJECTORY  
        - Score: [0–10]/10  
        - Justification: [Single sentence with specific evidence or quote]

        c) CUSTOMER TRUST & CONFIDENCE  
        - Score: [0–10]/10  
        - Justification: [Single sentence with specific evidence or quote]

        d) AGENT HANDLING QUALITY  
        - Score: [0–10]/10  
        - Justification: [Single sentence with specific evidence or quote]

        e) CLOSURE QUALITY  
        - Score: [0–10]/10  
        - Justification: [Single sentence with specific evidence or quote]

        ## 5. FINAL ASSESSMENT
        - **Normalized CSAT (0–10):** [Weighted Average]
        - **Executive Summary:** [3-sentence summary of why this score was given.]
        - **Actionable Coaching Tip:** [One specific thing the agent could do better next time.]

        ## 6. TRANSCRIPTION
    """

    def __init__(self, api_key, model="gemini-2.5-flash"):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def call_with_retry(self, parts):
        backoff = 1
        for _ in range(5):
            try:
                pause_event.wait()
                return self.client.models.generate_content(
                    model=self.model,
                    contents=[Content(parts=parts)],
                    config=GenerateContentConfig(temperature=0.2)
                )
            except Exception as e:
                if "429" in str(e) or "503" in str(e):
                    if retry_lock.acquire(False):
                        pause_event.clear()
                        time.sleep(backoff)
                        backoff *= 2
                        pause_event.set()
                        retry_lock.release()
                    else:
                        pause_event.wait()
                else:
                    raise
        raise RuntimeError("Gemini API failed after retries")

    def analyze(self, file_input, file_type, record_id):
        prompt = f"""
            # CALL METADATA
            - Record ID: {record_id}

            {self.PROMPT}
            """

        if file_type == "large":
            file_input = manager.wait_until_ready(file_input)
            parts = [
                Part.from_uri(
                    file_uri=file_input.uri,
                    mime_type=file_input.mime_type
                ),
                Part.from_text(text=prompt)
            ]
        else:
            parts = [
                file_input,
                Part.from_text(text=prompt)
            ]

        response = self.call_with_retry(parts)
        return response.text.strip()

# ------------------------------------------------------------------
# CSV PIPELINE
# ------------------------------------------------------------------
def generate_csv(records, api_key, output_csv="call_analysis.csv"):
    global manager

    downloader = AudioDownloader()
    manager = GeminiFileManager(api_key)
    analyzer = UnifiedCallAnalyzer(api_key)

    rows = []

    for rec in records:
        record_id = rec["record_id"]
        downloader.url = rec["recording_url"]

        logging.info(f"🚀 Processing {record_id}")
        audio_path = downloader.download(f"{record_id}.mp3")

        file_obj, file_type = manager.prepare_file(audio_path)

        analysis = analyzer.analyze(
            file_obj,
            file_type,
            record_id
        )

        rows.append({
            "record_id": record_id,
            "recording_url": rec["recording_url"],
            "analysis": analysis
        })

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["record_id", "recording_url", "analysis"]
        )
        writer.writeheader()
        writer.writerows(rows)

    logging.info(f"✅ CSV generated → {output_csv}")

# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
CALL_RECORDS = [
    {
        "record_id" : "291663327937",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=85fe084f-59aa-4289-a068-ae649f67d014&type=rec&token=T2N0dFg2OWwxVjZUYmFrcHE2Z3YyQ0lWYml2QzRhMGJuQUVIRzd2MXF2QkRzNWF2aHRzbHhLRDd5TzlVREpFVzo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "291733101256",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=3f5d43bc-106a-4508-8e02-f5935d53d686&type=rec&token=dDAvMUxsZHlYMUZ1S000RDczYmR6VVZ1bTNJajlkQ0R6Rk9qOFkrcjJqdGp5QnB2cHJpWlFyTi9DckpadEh5eTo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "290835003111",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=1767096063.94001&type=rec&token=OUxnUjRKQ0c4OTVYV09mdmR4cHJERnFjRVMwYUFHbUlEVzNUUm0xZTRKOXovS0xlMFdPOFpqT3JXb3c2RE0rNjo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "apphubspot",
        "recording_url" : "https://app-na2.hubspot.com/calls/49196845/review/284688159423?eschref=%2Fcontacts%2F49196845%2Fobjects%2F0-48%2Fviews%2Frecorded_calls%2Flist",
    },
    {
        "record_id" : "292172665555",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=c361db74-ccb8-4b4f-b375-e46befe07b35&type=rec&token=RkFiL3hrZ3ltODhKT0liazFUSlhiWVZiQm5GSEx1TExmV2xFTEdqMVQzZGpqK3BNUmwzaGxhU2svb3hCTUNvbDo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "292172658405",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=e1598b95-f290-48dc-a4f2-037985ab3014&type=rec&token=R1RFMXUxcWVLNXEyUWRnQ0NGSUdidG5mT0dRU1ZEeFozTWFrNmhiemd3QXorNWlQQzlQUmJmWnBpMUgrdUZBSzo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "294518645496",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=4fc0c3cd-3dea-403d-b43a-aee7299ad824&type=rec&token=Y0F5alRYcXRMNFl0RmVMQU9rTWduZDZCMlJWUEJ1U1g3R1ROY3JUb2ZTTklXRVE2WUhTb2Z3bG5tTTQwTS9ZVDo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "294606501607",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=2801b42f-6a38-411a-97c8-ad6c91867b25&type=rec&token=cW5IS0wvc2ZqMDF5aXJwUmVjT2p2Y1d6cDkzNW5ScGQrL2hFTU1CSU84T1dYTWRLSUkzZG0wMzluZUU4eG9CWDo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "294498352851",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=9499b82a-b2a9-444d-af81-c40fd9b7ce53&type=rec&token=MFY5T1FyaGo5SXRTa3VzbVg5VXc4SzNnUHRhdUFkQU1TS0lzbkpFWjdBaGxkTTNveEFKK0ZiQWxVK0hOaVBpcDo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "294638422726",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=4dc8a529-8db2-449e-a064-8ac20b9cf458&type=rec&token=dUl1RFpXNTcvZjd5NjJ5dlpNZzdKd2t6dkR5VUprZU5CZjFwR0tDSGtUcTZqeWJId3pOaHlob0xhWGRaNFc3bTo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "294496494324",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=dac88a90-53d9-466d-a973-c7115751a6ff&type=rec&token=RUN5MVUyU2p2VzJzYXowTjUxY0xGTmVta3N1aXBlR3RmZFdCWFk3dmg4RngwZGtzbEJVZktCNFowczhiSW9uQjo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "293926352572",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=ad212106-bd93-4290-a22c-bceb140501d6&type=rec&token=eXN6a1N5WU0zVzJQQUdTWmRHbFJDaFpWNzl2N1JjNmpCT1I2VWhKdjdEYytsZFdNM0pLK1kvM0lWYnZONjZvNDo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "294494590673",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=ebad58a7-d14c-4b7f-9992-72714e00975a&type=rec&token=ZUJnS1VLdEdFeDYxbmRzRkdvcll6b0g0V3o4ZnVzcWNQbldOakxpc2gvK0ljTTNvQWljM1k4bnlLQzZJWmR3VTo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
    {
        "record_id" : "294477402811",
        "recording_url" : "https://cloudphone.tatateleservices.com/file/recording?callId=ad7c238f-9704-4199-a291-f33337183d6c&type=rec&token=YS9Ed1ZJeTB6NURNMkNVcGRRczI5eUtoYXBVZTRvL0RESGdiT2h6ZTludEZPTWV2R2VkOGM0dC9ocklXRDZMVzo6YWIxMjM0Y2Q1NnJ0eXl1dQ%3D%3D",
    },
]


if __name__ == "__main__":
    load_dotenv()
    GEMINI_KEY = os.getenv("GEMINI_KEY")

    start = datetime.now()
    generate_csv(CALL_RECORDS, GEMINI_KEY)
    end = datetime.now()

    logging.info(f"⏱ Total time: {(end - start).total_seconds():.2f}s")
