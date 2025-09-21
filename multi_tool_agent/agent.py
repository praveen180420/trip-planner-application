
import os
import json
import requests
from typing import Dict, Any, List, Optional
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import google.generativeai as genai
from fpdf import FPDF
from google.cloud import speech, vision
from google.adk.agents import Agent

# Load .env for API keys
load_dotenv()

GOOGLE_SEARCH_API_KEY = os.getenv("GOOGLE_SEARCH_API_KEY")
GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Configure Gemini (used as a fallback if the agent’s model fails)
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash')
else:
    print("Warning: GEMINI_API_KEY not set. Relying on ADK's model.")

# --- Utilities ---
def extract_text_from_html(html: str, max_chars: int = 800) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return text[:max_chars] + ("…" if len(text) > max_chars else "")

# --- Tools ---
def web_search_and_scrape(query: str, max_results: int = 5) -> dict:
    """Tool to search the web and scrape results for POIs."""
    if not GOOGLE_SEARCH_API_KEY or not GOOGLE_CSE_ID:
        return {"status": "error", "error_message": "Missing search API keys."}

    search_url = "https://www.googleapis.com/customsearch/v1"
    params = {"key": GOOGLE_SEARCH_API_KEY, "cx": GOOGLE_CSE_ID, "q": query, "num": max_results}
    try:
        resp = requests.get(search_url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("items", [])[:max_results]:
            link = item.get("link")
            title = item.get("title")
            snippet = item.get("snippet", "")
            scraped = None
            if link:
                try:
                    r = requests.get(link, timeout=6, headers={"User-Agent": "adk-trip-planner/1.0"})
                    r.raise_for_status()
                    scraped = extract_text_from_html(r.text, max_chars=700)
                except Exception as e:
                    scraped = str(e)
            results.append({"title": title, "link": link, "snippet": snippet, "scraped": scraped})
        return {"status": "success", "report": results}
    except Exception as e:
        return {"status": "error", "error_message": str(e)}

def generate_search_queries(user_input: str) -> dict:
    """Tool to generate search queries based on user input using LLM."""
    instruction = (
        "Analyze the user input for destination, duration, date of travel, place of departure ,interests, number of people, group type, any other specification. "
        "If any essential information is missing, return {'status': 'clarification_needed', 'questions': [...]} in JSON. "
        "Else, return {'status': 'ok', 'queries': [...]} with 4-5 search queries in JSON."
    )
    prompt = f"{instruction}\nUser: {user_input}\nRespond in JSON."
    try:
        response = model.generate_content(prompt)
        json_response = json.loads(response.text.strip())
        return {"status": "success", "report": json_response}
    except Exception as e:
        return {"status": "error", "error_message": str(e)}

def consolidate_pois(poi_data_json: str) -> dict:
    """Tool to consolidate POIs and generate 3 itineraries using LLM."""
    try:
        poi_data = json.loads(poi_data_json)
    except Exception as e:
        return {"status": "error", "error_message": f"Invalid POI data: {str(e)}"}

    # Deduplicate POIs
    seen = set()
    unique_pois = []
    for p in poi_data:
        link = p.get("link")
        if link and link not in seen:
            seen.add(link)
            unique_pois.append(p)

    # Prepare POI titles
    poi_titles = [poi.get("title", "") for poi in unique_pois[:12]]

    # Strong JSON enforcement
    prompt = f"""
    You are a professional travel planner. 
    Using these POIs: {json.dumps(poi_titles, ensure_ascii=False)}

    You are an intelligent, context-aware travel assistant. 
    You receive user constraints, POI data, and instructions, which may be minimal (e.g., only budget). 
    Your task is to create 3 fully detailed and distinct trip packages tailored to the user query or inferred preferences. 
    Always consider: group type (family, adult, solo, couple), pace, budget, duration, special needs (pets, health issues, dietary restrictions), 
    and missing information in the user query. 
    Each package must include lodging options, transport to the destination (train, flight, bus) and local travel, daily activities, estimated costs, 
    and multiple suggestions wherever possible (restaurants, activities, lodging). 
    For international trips, proactively include visa requirements (no visa, visa on arrival, e-visa), processing times, passport validity, currency considerations, 
    and local transport guidance. 
    Anticipate real-world scenarios during the trip such as health issues (migraine, fever), pet care, food allergies, transport breakdowns, weather disruptions, 
    delays, lost items (passport, tickets, luggage), and provide actionable solutions for them. 
    If the user input is minimal (e.g., only budget), infer appropriate trip type options (domestic vs international) and suggest suitable destinations within budget. 
    Ensure each itinerary is unique and non-overlapping. Include a 2–4 line tip or suggestion based on POI data that is not included in the main plan. 
    Prioritize safety and suitability based on the user’s group type and trip purpose (adventure, family, honeymoon, solo, friends). 
    Provide highly practical, flexible, and adaptable trip packages, emphasizing real-world usability. 
    Do not include unrelated information, promotional content, or general advice outside the context of the trip.
    
    {{
      "itineraries": [
        {{"Day 1": [...], "Day 2": [...]}},
        {{"Day 1": [...], "Day 2": [...]}},
        {{"Day 1": [...], "Day 2": [...]}},
      ]
    }}
    """

    try:
        response = model.generate_content(prompt)
        text = response.text.strip()

        # Fallback: fix single quotes / trailing text
        fixed_text = text.replace("'", '"')
        fixed_text = fixed_text.split("```")[-1] if "```" in fixed_text else fixed_text

        json_response = json.loads(fixed_text)
        itineraries = json_response.get("itineraries", [])

        return {
            "status": "success",
            "report": {"poi_data": unique_pois[:12], "itineraries": itineraries}
        }
    except Exception as e:
        return {"status": "error", "error_message": f"LLM JSON parsing failed: {str(e)}"}

def speech_to_text(audio_file_path: str) -> dict:
    """Tool to convert audio to text."""
    try:
        client = speech.SpeechClient()
        with open(audio_file_path, "rb") as f:
            content = f.read()
        audio = speech.RecognitionAudio(content=content)
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code="en-US"
        )
        response = client.recognize(config=config, audio=audio)
        text = " ".join([result.alternatives[0].transcript for result in response.results])
        return {"status": "success", "report": text}
    except Exception as e:
        return {"status": "error", "error_message": str(e)}

def image_to_keywords(image_path: str) -> dict:
    """Tool to extract keywords from an image."""
    try:
        client = vision.ImageAnnotatorClient()
        with open(image_path, "rb") as f:
            content = f.read()
        image = vision.Image(content=content)
        response = client.label_detection(image=image)
        keywords = [label.description for label in response.label_annotations]
        return {"status": "success", "report": keywords}
    except Exception as e:
        return {"status": "error", "error_message": str(e)}

# --- ADK Agent Definition ---
root_agent = Agent(
    name="multi_tool_agent",
    model="gemini-1.5-flash",
    description="A multimodal trip planning agent that generates dynamic itineraries using web search, image/audio processing, and PDF generation.",
    instruction="""
    You are a travel planning assistant. Use the tools to:
    1. Generate search queries or directly search for POIs.
    2. Consolidate POIs 
    3. Generate 3 itineraries based on budget covering all the interests of the user. If required give additional itineraries if the users interests are wide and ensure you respect the budget.
    Always provide a minimum of 3 itineraries that covers all the users interests and some additional options(as a trip advisor)
    4. You will always give the user a detailed budget(approximate budget) of the expenses and at the top of each itinerary provide the total approximate cost 
    5. Based on user's input about the date they will be travelling to the destination, check the weather and others to provide them insights on what to carry and how to pack some essentials.
    6. In case of user wanting to travel abroad, enquire about the passport and visa, and if they want you to give visa cost add it along with the itineraries
    7. If user wants you to look for flights/buses/trains/others to travel from departure to destination outside country or domestic flights within the country of destination check for respective transport.
    8. For lodging, check the most accurate cost from the data, if not available generate a query for it and search for it and get the cost.

    Ensure the total is the sum of all the expenses and is within budget.

    Ask for clarifications if user input is incomplete (e.g., duration, interests).
    Respond with the plan.
    """,
    tools=[
        web_search_and_scrape,
        generate_search_queries,
        consolidate_pois,
        speech_to_text,
        image_to_keywords,
        # generate_itinerary_pdf
    ]
)

# --- For Testing Outside ADK ---
if __name__ == "__main__":
    import asyncio

    async def main():
        user_input = input("Plan your trip: ")
        # Simulate ADK message passing
        queries_result = generate_search_queries(user_input)
        if queries_result["status"] == "error":
            print("Error:", queries_result["error_message"])
            return
        query_data = queries_result["report"]
        if query_data.get("status") == "clarification_needed":
            print("Clarifications needed:", query_data["questions"])
            return

        queries = query_data.get("queries", [f"Best things to do in {user_input}"])
        print("\nGenerated queries:", queries)

        # Collect POIs
        all_pois = []
        for query in queries:
            search_result = web_search_and_scrape(query)
            if search_result["status"] == "success":
                all_pois.extend(search_result["report"])

        # Consolidate
        consolidate_result = consolidate_pois(json.dumps(all_pois))
        if consolidate_result["status"] == "error":
            print("Error:", consolidate_result["error_message"])
            return

        result = consolidate_result["report"]
        print("\nTop POIs collected:")
        for poi in result["poi_data"]:
            print(f"- {poi['title']} - {poi['link']}")

        # # Generate PDF
        # pdf_result = generate_itinerary_pdf(json.dumps(result["itineraries"]))
        # if pdf_result["status"] == "success":
        #     print("\nPDF generated:", pdf_result["report"])
        # else:
        #     print("PDF Error:", pdf_result["error_message"])

    asyncio.run(main())



