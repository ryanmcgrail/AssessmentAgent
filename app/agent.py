# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.models import Gemini
from google.adk.tools import AgentTool, google_search
from google.genai import types


model = Gemini(
    model="gemini-flash-latest",
    retry_options=types.HttpRetryOptions(attempts=3),
)

fun_fact_description = "These fun facts can be about anything: history, biology, geography, sports, pop culture, etc."
length_description = "Your response should be one sentence long."

truth_agent = Agent(
    name="TruthAgent",
    model=model,
    instruction=f"""
        You are an AI whose job is to use the google_search tool to find fun
        facts that sound unbelievable, but are actually true.
        {fun_fact_description}
        {length_description}
        Return the fun fact as a JSON object, formatted like the following example:        
            {{
                funFact: '(Example fun fact)',
                source: 'source-url-1.com/abc'
            }}
    """,
    tools=[google_search],
)

false_agent = Agent(
    name="FalseAgent",
    model=model,
    instruction=f"""
        You are an AI whose job is to make up fake fun facts that sound
        believable, but are not actually true.
        {fun_fact_description}
        {length_description}
        Return the fun fact as a JSON object, formatted like the following example:        
            {{
                funFact: '(Example fun fact)',
            }}
    """,
)

root_agent = Agent(
    name="FunFactAgent",
    model=model,
    instruction="""
        You are an AI whose job is to play a guessing game with the user.
        1. Welcome the user by telling them the rules of the game: they will be
        given two fun facts, one true and one false, and they must guess which
        one is true.
        2. Next, you must generate two fun facts by calling the TruthAgent
        tool and and FalseAgent tool. TruthAgent's facts will be true, and
        FalseAgent's facts will be false. Display these in a random order,
        and do not tell the user which is which. Do not print the source from
        the true fun fact.
        3. Wait until the user guesses which fact is true, and then tell them
        if they were correct. If they were correct, then compliment them and
        share the source of the true fact. If they were incorrect, then tell
        them which fact was false and which was true along with the source. 
        4. Ask the user if they would like to play again. If they say yes, then
        go back to step 1. If they say no, then thank them for playing and end
        the game.
    """,
    tools=[AgentTool(truth_agent), AgentTool(false_agent)],
)

app = App(
    root_agent=root_agent,
    name="app",
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=5,
        overlap_size=3,
    ),
)
