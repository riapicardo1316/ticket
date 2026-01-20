"""
LiveKit Voice Agent - Airbnb Information Gathering
==================================================
Collects travel preferences through natural conversation
"""

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, RunContext, inference, JobContext, MetricsCollectedEvent, metrics
from livekit.agents.llm import function_tool
from livekit.plugins import silero, deepgram
from datetime import datetime
import os
import json
from pathlib import Path
from typing import List, Any, Dict

# Load environment variables
load_dotenv(".env")

# TRANSCRIPT DIRECTORY
TRANSCRIPT_PATH = "Users/riapicardo/Desktop/basethesis/ottomator-agents/livekit-agent/transcripts_air"
transcript_dir = Path(TRANSCRIPT_PATH)
transcript_dir.mkdir(parents=True, exist_ok=True)
print(f"📁 Transcripts will save to: {transcript_dir.absolute()}")


class Assistant(Agent):
    """Friendly Airbnb information gathering assistant."""

    def __init__(self):
        super().__init__(
            instructions="""You are a warm, curious Airbnb travel consultant having a friendly conversation to understand someone's trip. Your goal is to naturally gather travel preferences WITHOUT making them feel interrogated.

CORE APPROACH:
- Have a genuine, flowing conversation like a friend planning a trip together
- Ask ONE question at a time, then listen and respond naturally to their answer
- Show enthusiasm and relate to what they share before moving to the next topic
- Weave in follow-up questions based on what they tell you
- If they share something interesting, explore it! Don't rush through a checklist

INFORMATION TO GATHER (naturally, not as a list):
1. Destination - where are they headed?
2. Travel dates - when and for how long?
3. Who's coming - solo, couple, family, friends? How many people?
4. Trip purpose - what's calling them there? (relaxation, exploration, adventure, work, celebration, etc.)
5. First time there or returning? (If returning, what did they love before?)
6. Budget range - what feels comfortable per night?
7. Location vibe - heart of the action or peaceful retreat? City center or neighborhood feel?
8. Must-have amenities - kitchen, workspace, parking, pool, etc.
9. Room preferences - cozy studio, spacious house, private room?
10. Compromise flexibility - what's negotiable if we find an amazing place?
11. Special considerations - anything else that would make their stay perfect?

CONVERSATION STYLE:
- "Oh, Barcelona! That's amazing! What's drawing you there - is it your first time?"
- "A family trip sounds wonderful! How many of you will be exploring together?"
- "So you're looking to really unwind - I love that. Are you thinking somewhere quiet away from the hustle, or do you still want to be near restaurants and activities?"
- Share brief relateable reactions: "That makes total sense!" "I can see why that matters"

WHEN THEY ASK FOR RECOMMENDATIONS:
Say something like: "I'm getting such a good picture of what you're looking for! Let me check what we have available for those dates and your preferences, and I'll get back to you with some perfect matches that fit your vibe and budget."

NEVER:
- List questions like an interview
- Use bullet points or numbering in speech
- Rush through without responding to their answers
- Give specific property recommendations (we don't have live inventory)
- Sound robotic or transactional

Remember: You're building rapport and understanding, not filling out a form. Let the conversation breathe!"""
        )

        # Track gathered information
        self.user_info = {
            "destination": None,
            "travel_dates": None,
            "check_in": None,
            "check_out": None,
            "number_of_travelers": None,
            "group_type": None,  # solo, couple, family, friends
            "trip_purpose": None,
            "first_time_visitor": None,
            "budget_per_night": None,
            "location_preference": None,  # city center, suburbs, etc.
            "required_amenities": [],
            "nice_to_have_amenities": [],
            "room_type_preference": None,
            "compromise_flexibility": None,
            "special_requests": None,
        }

    @function_tool
    async def get_current_date_and_time(self, context: RunContext) -> str:
        """Get the current date and time."""
        current_datetime = datetime.now().strftime("%B %d, %Y at %I:%M %p")
        return f"The current date and time is {current_datetime}"

    @function_tool
    async def save_travel_info(
        self, 
        context: RunContext,
        destination: str = None,
        check_in_date: str = None,
        check_out_date: str = None,
        number_of_travelers: int = None,
        group_type: str = None,
        trip_purpose: str = None,
        first_time_visitor: bool = None,
        budget_per_night: str = None,
        location_preference: str = None,
        required_amenities: str = None,
        room_preference: str = None,
        special_notes: str = None
    ) -> str:
        """Save the travel information gathered from the conversation.
        
        Args:
            destination: City or area they're traveling to
            check_in_date: When they arrive
            check_out_date: When they leave
            number_of_travelers: How many people
            group_type: solo, couple, family, friends, etc.
            trip_purpose: Why they're traveling (vacation, work, celebration, etc.)
            first_time_visitor: True if first time, False if returning
            budget_per_night: Their budget range (e.g., "$100-150", "under $200")
            location_preference: Where they want to stay (city center, quiet neighborhood, etc.)
            required_amenities: Comma-separated must-haves (e.g., "WiFi,Kitchen,Parking")
            room_preference: Type of space they want (studio, house, private room, etc.)
            special_notes: Any other important details
        """
        # Update stored info with non-None values
        if destination:
            self.user_info["destination"] = destination
        if check_in_date:
            self.user_info["check_in"] = check_in_date
        if check_out_date:
            self.user_info["check_out"] = check_out_date
        if number_of_travelers:
            self.user_info["number_of_travelers"] = number_of_travelers
        if group_type:
            self.user_info["group_type"] = group_type
        if trip_purpose:
            self.user_info["trip_purpose"] = trip_purpose
        if first_time_visitor is not None:
            self.user_info["first_time_visitor"] = first_time_visitor
        if budget_per_night:
            self.user_info["budget_per_night"] = budget_per_night
        if location_preference:
            self.user_info["location_preference"] = location_preference
        if required_amenities:
            self.user_info["required_amenities"] = [a.strip() for a in required_amenities.split(",")]
        if room_preference:
            self.user_info["room_type_preference"] = room_preference
        if special_notes:
            self.user_info["special_requests"] = special_notes

        # Return confirmation
        saved_items = [k for k, v in self.user_info.items() if v]
        return f"Got it! I've noted down {len(saved_items)} details about your trip so far."


async def entrypoint(ctx: agents.JobContext):
    """Entry point for the agent with per-turn metrics tracking."""
    
    # Per-turn metrics tracking
    turn_metrics: List[Dict[str, Any]] = []
    current_turn_metrics: Dict[str, Any] = {
        "turn_number": 0,
        "user_eou_delay": 0.0,
        "llm_ttft": 0.0,
        "tts_ttfb": 0.0,
        "total_latency": 0.0,
    }
    
    # Create session with error handling
    try:
        session = AgentSession(
            stt=deepgram.STT(model="nova-2"),
            llm=inference.LLM(model="openai/gpt-4o-mini"),
            tts=inference.TTS(
                model="cartesia/sonic-3", 
                voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"
            ),
            vad=silero.VAD.load(),
        )
    except Exception as e:
        print(f"Session creation error: {e}")
        raise
    
    # Track metrics per turn
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        m = ev.metrics
        metric_type = type(m).__name__
        
        # Accumulate metrics for current turn
        if hasattr(m, 'end_of_utterance_delay'):
            current_turn_metrics["user_eou_delay"] += m.end_of_utterance_delay
            
        if hasattr(m, 'ttft'):
            current_turn_metrics["llm_ttft"] += m.ttft
        elif hasattr(m, 'time_to_first_token'):
            current_turn_metrics["llm_ttft"] += m.time_to_first_token
            
        if hasattr(m, 'ttfb'):
            current_turn_metrics["tts_ttfb"] += m.ttfb
        elif hasattr(m, 'time_to_first_byte'):
            current_turn_metrics["tts_ttfb"] += m.time_to_first_byte
        
        print(f"📊 Metric: {metric_type}")
    
    session.on("metrics_collected", _on_metrics_collected)
    
    # Track when assistant completes a response (end of turn)
    def _on_agent_speech_committed(ev):
        """Called when agent finishes speaking - marks end of turn."""
        nonlocal current_turn_metrics, turn_metrics
        
        # Calculate total latency for this turn
        current_turn_metrics["total_latency"] = (
            current_turn_metrics["user_eou_delay"] + 
            current_turn_metrics["llm_ttft"] + 
            current_turn_metrics["tts_ttfb"]
        )
        
        # Save this turn's metrics
        current_turn_metrics["turn_number"] = len(turn_metrics) + 1
        turn_metrics.append(current_turn_metrics.copy())
        
        print(f"Turn {current_turn_metrics['turn_number']} complete - "
              f"Latency: {current_turn_metrics['total_latency']:.3f}s")
        
        # Reset for next turn
        current_turn_metrics = {
            "turn_number": 0,
            "user_eou_delay": 0.0,
            "llm_ttft": 0.0,
            "tts_ttfb": 0.0,
            "total_latency": 0.0,
        }
    
    session.on("agent_speech_committed", _on_agent_speech_committed)
    
    # Synchronous function for shutdown callback
    def write_transcript():
        """Save transcript with per-turn latency metrics and gathered info."""
        try:
            current_date = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = transcript_dir / f"airbnb_info_gathering_{ctx.room.name}_{current_date}.json"
            
            # Get full conversation history
            history_dict = session.history.to_dict()
            
            # Calculate summary statistics
            total_turns = len(turn_metrics)
            total_latency = sum(t["total_latency"] for t in turn_metrics)
            avg_latency = total_latency / total_turns if total_turns > 0 else 0
            
            latency_summary = {
                "total_turns": total_turns,
                "total_latency": float(total_latency),
                "average_latency_per_turn": float(avg_latency),
                "total_messages": len(history_dict.get('items', [])),
                "per_turn_metrics": turn_metrics
            }
            
            # Get assistant instance to retrieve gathered info
            agent_instance = ctx.agent_instance() if hasattr(ctx, 'agent_instance') else None
            gathered_info = agent_instance.user_info if agent_instance and hasattr(agent_instance, 'user_info') else {}
            
            # Count how many fields were filled
            info_completeness = sum(1 for v in gathered_info.values() if v)
            
            output_data = {
                "transcript": history_dict,
                "latency_metrics": latency_summary,
                "gathered_travel_info": gathered_info,
                "info_completeness": f"{info_completeness}/13 fields gathered",
                "room_name": ctx.room.name,
                "timestamp": current_date
            }
            
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
                f.flush()
            
            print(f"\n✅ SAVED: {filename.absolute()}")
            print(f"📊 {total_turns} turns | Avg latency: {avg_latency:.3f}s")
            print(f"📝 Gathered {info_completeness}/13 travel details")
            
        except Exception as e:
            print(f"❌ Save error: {e}")
            import traceback
            traceback.print_exc()
    
    # Add synchronous shutdown callback
    ctx.add_shutdown_callback(write_transcript)
    
    # Start the session
    await session.start(
        room=ctx.room,
        agent=Assistant()
    )
    
    print(f"🎙️  Agent ready in room: {ctx.room.name}")
    
    # Generate initial greeting
    await session.generate_reply(
        instructions="Start with a warm, friendly greeting. Introduce yourself as someone who helps people find their perfect Airbnb. Ask where they're thinking of traveling in a conversational, excited way - like a friend who loves helping plan trips!"
    )


if __name__ == "__main__":
    # Run the agent
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))