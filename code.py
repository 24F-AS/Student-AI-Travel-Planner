import streamlit as st
from google import genai
from google.genai import errors as genai_errors

# ---------------- Page configuration ----------------
st.set_page_config(
    page_title="Student AI Travel Planner",
    page_icon="✈️",
    layout="wide",
)

st.title("🎒 Student AI Travel Planner")
st.markdown(
    """
Plan a student-friendly trip with **named attractions, food recommendations,
budget stays, and a day-wise itinerary** generated using Generative AI.
"""
)
st.divider()

# ---------------- Sidebar configuration ----------------
with st.sidebar:
    st.header("⚙️ AI Configuration")

    # Prefer Streamlit Secrets in deployed apps; otherwise accept a token in the UI.
    try:
        secret_token = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        # No .streamlit/secrets.toml file is configured locally.
        secret_token = ""
    api_token_input = st.text_input(
        "Google Gemini API Key",
        type="password",
        help="Create an API key in Google AI Studio.",
    )
    gemini_api_key = api_token_input.strip() or secret_token

    model_id = st.text_input(
        "Model ID",
        value="gemini-3.8-flash",
        help=(
            "Choose a Gemini model available to your Google AI Studio account. "
            "Availability and quotas can change."
        ),
    )

    st.caption(
        "Your token is used only for the API request. For deployment, store it "
        "as GEMINI_API_KEY in Streamlit Secrets instead of hard-coding it."
    )
    st.markdown("### Technologies")
    st.markdown(
        "- Python\n"
        "- Streamlit\n"
        "- Google Gemini API\n"
        "- Generative AI / prompt engineering"
    )

# ---------------- Prompt construction ----------------
def build_travel_prompt(destination, days, budget, interests, travelers, starting_point):
    interests_text = ", ".join(interests) if interests else "general sightseeing"

    budget_guidance = {
        "Shoestring/Backpacker": (
            "Prioritize hostels, dorm beds, street food, public transport, "
            "free attractions, and low-cost activities."
        ),
        "Standard Student": (
            "Prioritize affordable guesthouses/hostels, reasonably priced local "
            "restaurants, public transport or shared cabs, and a mix of free "
            "and paid attractions."
        ),
        "Comfortable": (
            "Suggest comfortable but sensible accommodation, a mix of local "
            "and well-reviewed restaurants, and convenient transport."
        ),
    }[budget]

    return f"""
Create a practical, specific travel plan. The user wants to visit {destination}.
Trip duration: {days} days.
Budget category: {budget}.
Number of travelers: {travelers}.
Starting point (if supplied): {starting_point or "Not specified"}.
Interests: {interests_text}.
Budget guidance: {budget_guidance}

IMPORTANT INSTRUCTIONS:
1. Recommend SPECIFIC, well-known attractions and named places in or reasonably
   near {destination}. Do not write vague phrases such as "explore local streets"
   or "visit nearby attractions" when a real place name can be provided.
2. For every day, suggest distinct places and activities. Do not repeat the same
   itinerary or attractions across days unless there is a clear reason.
3. Include a morning, afternoon, and evening plan for each day.
4. Match recommendations to the selected interests: {interests_text}.
5. Include 3-5 named food options (restaurants, cafes, dhabas, or street-food
   areas) with a short explanation of what they are good for and a student-friendly
   price estimate in INR per person where reasonably known.
6. Include 2-4 named budget accommodation options (hostels, guesthouses, or
   budget hotels), with an approximate nightly price in INR where reasonably
   known. Do not invent exact live prices or claim availability.
7. Give approximate local transport suggestions and a rough per-person budget
   breakdown in INR. Clearly label all prices as estimates, not live quotes.
8. Do not claim that you checked live opening hours, prices, bookings, weather,
   or availability. If a fact or price is uncertain, say "please verify before
   booking" rather than making it up.
9. If a requested interest is not suitable for the destination or season, explain
   that and suggest a sensible alternative.
10. Do not invent businesses or attractions. If you are unsure of a specific
    business name, provide a known area/market and clearly say that the user
    should verify current options.
11. Keep the answer useful, organized, and realistic for students.

Use this exact structure:

# {days}-Day Itinerary for {destination}
## Trip overview
- Best areas to explore:
- Budget approach:

## Day 1
### Morning
### Afternoon
### Evening
### Food nearby

Repeat the Day section for every day, with different activities.

## Affordable food recommendations
Use a table with: Name/area | What to try | Approx. cost per person (INR).

## Budget accommodation
Use a table with: Name | Area | Approx. nightly cost (INR) | Notes.

## Estimated budget per person
Break down accommodation, food, local transport, activities, and total.

## Practical tips
Include transport, safety, and booking/verification tips.

Remember: this is a recommendation plan, not a live booking or price-checking service.
"""

# ---------------- Google Gemini generation ----------------
def generate_itinerary(prompt, token, model):
    client = genai.Client(api_key=token)
    response = client.models.generate_content(
        model=model,
        contents=(
            "You are a careful travel-planning assistant specializing in realistic, "
            "student-friendly trips in India. Be specific, avoid repetition, distinguish "
            "estimates from verified facts, and never pretend to have live booking or "
            "price data.\n\n" + prompt
        ),
        config={
            "temperature": 0.55,
            "max_output_tokens": 5000,
        },
    )
    content = response.text
    if not content or not content.strip():
        raise ValueError("The Gemini model returned an empty response.")
    return content.strip()


# ---------------- User input ----------------
st.subheader("Tell us about your trip")

with st.form("trip_form"):
    col1, col2 = st.columns(2)

    with col1:
        destination = st.text_input(
            "📍 Destination",
            placeholder="e.g., Dehradun, Manali, Goa",
        )
        budget = st.selectbox(
            "💰 Budget type",
            [
                "Shoestring/Backpacker",
                "Standard Student",
                "Comfortable",
            ],
            index=1,
        )
        starting_point = st.text_input(
            "🚉 Starting point (optional)",
            placeholder="e.g., Delhi",
        )

    with col2:
        duration = st.number_input(
            "📅 Duration (days)",
            min_value=1,
            max_value=14,
            value=3,
            step=1,
        )
        travelers = st.number_input(
            "👥 Number of travelers",
            min_value=1,
            max_value=20,
            value=1,
            step=1,
        )
        interests = st.multiselect(
            "🎯 Key interests",
            [
                "Trekking",
                "Beaches",
                "Historical Sites",
                "Local Food",
                "Nightlife",
                "Photography",
                "Nature",
                "Shopping",
                "Adventure",
                "Culture",
            ],
            default=["Local Food"],
        )

    submitted = st.form_submit_button(
        "🚀 Generate AI Itinerary",
        use_container_width=True,
        type="primary",
    )

# ---------------- Generate and display ----------------
if submitted:
    if not destination.strip():
        st.warning("Please enter a destination.")
    elif not gemini_api_key:
        st.error(
            "A Gemini API key is required. Add it in the sidebar or configure "
            "GEMINI_API_KEY in Streamlit Secrets. Demo output is disabled so the app "
            "does not present simulated text as real AI output."
        )
    elif not model_id.strip():
        st.error("Please enter a Google Gemini model ID.")
    else:
        prompt = build_travel_prompt(
            destination=destination.strip(),
            days=int(duration),
            budget=budget,
            interests=interests,
            travelers=int(travelers),
            starting_point=starting_point.strip(),
        )

        try:
            with st.spinner(
                "🤖 Generating specific attractions, food options, stays and "
                "your day-wise plan..."
            ):
                itinerary = generate_itinerary(
                    prompt=prompt,
                    token=gemini_api_key,
                    model=model_id.strip(),
                )

            st.session_state["last_itinerary"] = itinerary
            st.session_state["last_destination"] = destination.strip()
            st.success("AI itinerary generated successfully!")

        except genai_errors.APIError as exc:
            st.error(
                "Google Gemini could not complete the request. Check that your "
                "API key is valid, the selected model is available to your account, "
                "and you have not exceeded the model quota or rate limit."
            )
            with st.expander("Technical error details"):
                st.code(str(exc))

        except Exception as exc:
            st.error(
                "Something went wrong while generating the itinerary. Please "
                "check your internet connection, Gemini API key, model ID and Google AI Studio "
                "quota or rate limits."
            )
            with st.expander("Technical error details"):
                st.code(f"{type(exc).__name__}: {exc}")

if st.session_state.get("last_itinerary"):
    st.divider()
    st.subheader(
        f"🗺️ Your AI Travel Plan: {st.session_state.get('last_destination', '')}"
    )
    st.markdown(st.session_state["last_itinerary"])
    st.caption(
        "Prices and recommendations are AI-generated estimates, not verified "
        "live rates. Confirm business details, opening hours and prices before travel."
    )
