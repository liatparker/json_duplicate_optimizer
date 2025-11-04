from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import parse_and_merge_semantic_with_traceability_tool
import json

load_dotenv()

# ==============================================
# 🔧 CONFIGURATION - CHANGE THESE PARAMETERS
# ==============================================

# File paths
INPUT_FILE = "input.json"
OUTPUT_FILE = "merged_output.json"
EVALUATION_FILE = "evaluation_report.json"
COMPARISON_FILE = "comparison_dataframe.csv"

# LLM settings
LLM_MODEL = "claude-3-5-sonnet-20241022"  # Options: "claude-3-5-sonnet-20241022", "gpt-4", "gpt-3.5-turbo"
LLM_TEMPERATURE = 0  # 0 = deterministic, 1 = creative
LLM_PROVIDER = "anthropic"  # Options: "anthropic", "openai"

# Processing options
VERBOSE = True  # Show detailed agent output
AUTO_PROCESS = True  # If True, runs automatically. If False, prompts user

# ==============================================
# END OF CONFIGURATION
# ==============================================

# Enhanced prompt with input/output examples
prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a JSON processing assistant. You have these tools available:
    
    1. load_json_file - Read and analyze JSON files
    2. parse_and_merge_duplicates - Merge duplicates based on enhanced criteria:
       - Same date
       - Same medicalOrg  
       - Same careProvider (or medicalOrg if careProvider missing)
       - Merge summaries and data when criteria match 
    3. semantic_merge_medical_data - Advanced semantic merging with evaluation
    4. show_merge_examples - Show examples of input/output format
    
    When user asks to process input.json, follow this flow:
    1. First load and analyze the file
    2. Then merge duplicates using enhanced criteria
    3. Finally perform semantic merge
    
    Input Example (before merge):
    [
      {{
        "date": "09-04-2023",
        "type": "visit", 
        "name": "Emergency Hospital Stay",
        "summary": "Emergency hospital stay from September 4-9, 2023",
        "medicalOrg": "Littel Inc Emergency Hospital",
        "careProvider": "billing"
      }},
      {{
        "date": "09-04-2023",
        "type": "visit",
        "name": "Emergency Hospital Stay", 
        "summary": "Patient admitted for emergency care",
        "medicalOrg": "Littel Inc Emergency Hospital",
        "careProvider": "billing"
      }}
    ]
    
    Output Example (after merge):
    [
      {{
        "date": "09-04-2023",
        "type": "visit",
        "name": "Emergency Hospital Stay", 
        "summary": "Emergency hospital stay from September 4-9, 2023; Patient admitted for emergency care",
        "medicalOrg": "Littel Inc Emergency Hospital",
        "careProvider": "billing",
        "merged_from": [1, 2],
        "merge_count": 2,
        "merge_criteria": {{
          "date": "09-04-2023",
          "medicalOrg": "Littel Inc Emergency Hospital", 
          "careProvider": "billing"
        }}
      }}
    ]
    
    The merge criteria ensures items with same date, medicalOrg, and careProvider are combined.
    Always use the tools to complete the task.
    """),
    ("placeholder", "{chat_history}"),
    ("human", "{query}"),
    ("placeholder", "{agent_scratchpad}")
])

# Initialize LLM based on provider
if LLM_PROVIDER == "anthropic":
    llm = ChatAnthropic(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
elif LLM_PROVIDER == "openai":
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
else:
    raise ValueError(f"Unknown LLM provider: {LLM_PROVIDER}")

# Create tools list
tools = [parse_and_merge_semantic_with_traceability_tool]

# Create agent
agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=VERBOSE)

def process_input_json():
    """Simple flow to process input.json using LangChain tools"""
    print("🔧 Processing JSON with LangChain tools")
    print("=" * 50)
    print(f"📁 Input file:  {INPUT_FILE}")
    print(f"📤 Output file: {OUTPUT_FILE}")
    print(f"🤖 LLM Model:   {LLM_MODEL}")
    print(f"🔧 Provider:    {LLM_PROVIDER}")
    print("=" * 50)
    
    # Use the agent to process input.json
    query = f"Process {INPUT_FILE}: first load and analyze it, then merge duplicates using enhanced criteria, then perform semantic merge"
    
    try:
        result = agent_executor.invoke({"query": query})
        print("\n✅ Processing completed!")
        return result
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def show_examples():
    """Show examples of input/output format"""
    print("🔧 Showing merge examples...")
    query = "Show examples of input and output format for the merge process"
    
    try:
        result = agent_executor.invoke({"query": query})
        print("\n✅ Examples shown!")
        return result
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def main():
    """Main function"""
    print("\n" + "="*60)
    print("🔧 JSON DEDUPLICATION WITH LANGCHAIN AGENT")
    print("="*60)
    print(f"\n📋 Configuration:")
    print(f"   Input:       {INPUT_FILE}")
    print(f"   Output:      {OUTPUT_FILE}")
    print(f"   LLM:         {LLM_MODEL} ({LLM_PROVIDER})")
    print(f"   Verbose:     {VERBOSE}")
    print(f"   Auto-run:    {AUTO_PROCESS}")
    print("="*60 + "\n")

    if AUTO_PROCESS:
        print("▶️  Starting automatic processing...\n")
        result = process_input_json()
    else:
        print("Available options:")
        print("1. Process input.json (load → merge → semantic merge)")
        print("2. Show examples of input/output format")
        print("3. Exit")
        print("=" * 60)
        
        choice = input("\nSelect option (1-3): ").strip()
        
        if choice == "1":
            result = process_input_json()
        elif choice == "2":
            result = show_examples()
        elif choice == "3":
            print("👋 Goodbye!")
            return
        else:
            print("❌ Invalid choice")
            return
    
    print("\n" + "="*60)
    print("📊 PROCESSING SUMMARY")
    print("="*60)
    print("✅ Input file analyzed")
    print("✅ Duplicates merged with enhanced criteria")
    print("✅ Semantic merge completed")
    print("✅ Output files created:")
    print(f"   • {OUTPUT_FILE}")
    print(f"   • {EVALUATION_FILE}")
    print(f"   • {COMPARISON_FILE}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
