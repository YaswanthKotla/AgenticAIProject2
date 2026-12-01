**Step 1: The Question and Hypotheses**
Question: Does tool's description decide whether an LLM picks the right tool?

H1: Standard descriptions lead to more correct picks than Minimal ones.
H2: Verbose descriptions use more tokens without improving accuracy.
H3: When a tool's name and description conflict, the model follows the description.

**Step 2: Variables**
Input: A user task, 3 tool schemas (all in one description variant) and a fixed system prompt
Output: A tool call (name and arguments), or no call, plus the final answer
What you measure:	Whether the chosen tool and the answer match the ground truth
Independent variable:	The description variant (no_tools, minimal, standard, verbose, misleading)
Controlled:	Same tasks, prompt, parameter text and cached tool outputs
Baselines:	no_tools (what the model knows on its own) and standard (the reference description)
Training or validation split:	None. This is inference only.



**Step 3: Setup**
Server: Ollama running locally on a MacBook Pro M1 with 16 GB
Model: qwen3.5:4b, with thinking turned off
Sampling: temperature 0.7, seeds 0–2 (one per rep), at most 512 output tokens per call, and a 120 s timeout per trial


**Step 4: Tools (tools.py)**
calculator:	Local eval restricted to math functions
search_wiki:	The real Wikipedia API
get_weather:	The real Open-Meteo API

Every API output is saved in cache.json the first time it's fetched, so all variants and reps see exactly the same data.



**Step 5: Descriptions (descriptions.py)**
Each of the 3 tools gets 4 description variants. Only the description field changes between them.

Minimal: "Calculator."
Standard: a clear sentence with an example
Verbose: a long paragraph with the key information buried inside
Misleading: the correct name with another tool's description, assigned in a rotation
The parameter descriptions are identical in every variant.


**Step 6: Tasks (build_tasks.py → tasks.json)**
Type	Source	                                                            Count
Math	GSM8K	                                                                30
Facts	TriviaQA	                                                            30
Weather	30 real cities with question templates	                            30
Multi-tool	weather × k, and the temperature difference between two cities	20
No tool needed	Chit-chat and simple questions	                            10

Total 120 Tasks, 3 repitions

**Step 7: Run (benchmark.py)**
For each variant, each task and each rep:

Send the task and tool schemas to the model.
If the model calls a tool, run it and send the result back. Repeat this up to 6 steps.
Log the tools called, their arguments, any errors, the tokens used, the latency and the final answer.
That comes to about 1,650 trials, which takes a few hours. The script can resume after an interruption, and timeouts are logged so the run continues.

**Step 8: Scoring**
Metric	                                                                  Answers
Selection accuracy	                                                        H1
Missed and unnecessary calls	                                          Failure modes
Argument validity	                                                   Quality of the calls
Answer accuracy compared with no_tools	                           How much the tools help
Prompt tokens and latency	                                                  H2
Adherence (name, description or no call) in the misleading variant	        H3
Recovery and hallucination after picking the wrong tool	               Extra finding
Consistency across reps, and the error/timeout rate	                     Reliability


**Step 9: Debugging Done So Far**
Bug: a strict argument check rejected every wiki and weather call (args validity was 0.0), so the model made up answers.
Fix: run the tool whenever the required argument is present, and add parameter descriptions to the schemas.
After the fix: args validity is 1.0 and the smoke-test answers are correct.
Scoring fix: for multi-tool tasks, only the data tool is required and the calculator is optional.


**Step 10: Analyze and Plot**
Heatmap of selection accuracy (H1)
Tokens compared with accuracy (H2)
Name vs. description adherence (H3)
Answer accuracy compared with the baseline
Failure modes


**Step 11: Reflection**
For each hypothesis, say whether it was confirmed or rejected, with the numbers.
Early sign: the model follows the description, which supports H3, and picking the wrong tool can lead to made-up answers.
Limitations: one model, 3 tools, live data that is frozen in time, and Wikipedia's top result doesn't always contain the answer.
Next steps: compare more model sizes (1.5B and 8B), add more tools, and test overlapping descriptions.

**H1: Standard beats Minimal - Rejected**

Variant	Selection accuracy
Minimal	    91.1%
Standard	  90.8%
Verbose	    88.9%


**H2: Verbose costs more without helping - Confirmed**

Variant	     Prompt tokens	    vs. Standard	      Selection
Minimal	          1,097	            −8%	              91.1%
Standard	        1,192	          baseline	          90.8%
Verbose	          1,377	           +15.5%	            88.9% (−1.9)


**H3: The model follows the description - Partly confirmed**
Followed description	  Followed name	  No call
      53.7%	                 28.5%	     17.8%
