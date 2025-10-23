# chatbot.py
import pandas as pd

def get_chatbot_response(user_query: str, suggestions: list, kpis: dict, overall_health: float):
    """
    Generates a plain-language response based on pre-defined questions and simulation results.
    """
    suggestions_df = pd.DataFrame(suggestions)
    critical_issues = suggestions_df[suggestions_df['Predicted Failure'] != 'N/A']

    if user_query == "What should we do this week to avoid outages?":
        if not critical_issues.empty:
            response = "The AI predicts potential issues. The highest priority is:\n\n"
            # Get the first critical issue
            issue = critical_issues.iloc[0]
            response += f"- **Component:** {issue['Component']}\n"
            response += f"- **Action:** {issue['Recommendation']}\n"
            response += f"- **Urgency:** Address within the predicted failure window of **{issue['Predicted Failure']}**."
            return response
        else:
            return (
                "All systems appear stable. The AI recommends routine checks. "
                "Focus on proactive maintenance, such as ensuring PV panels are clean for maximum generation."
            )

    elif user_query == "Explain the current health score.":
        score = overall_health
        response = f"The overall system health score is **{score:.0f}%**.\n\n"
        if score > 90:
            response += "This is excellent. It indicates that all components are operating within normal parameters under the simulated load."
        elif 70 <= score <= 90:
            response += "This is good, but indicates minor stress or slight performance degradation in one or more components. No immediate action is required, but monitoring is advised."
        else:
            response += "This is a warning. The AI has detected significant anomalies (e.g., high temperatures, voltage spikes). Please check the Predictive Maintenance panel for urgent recommendations."
        return response

    elif user_query == "What is the biggest risk right now?":
        if not critical_issues.empty:
            issue = critical_issues.iloc[0]
            return f"The biggest risk is the **{issue['Component']}**. The AI flagged this due to: *{issue['Issue']}*. It's crucial to address this to prevent potential failure."
        else:
            return "Currently, there are no high-risk component failures predicted. The primary operational risk would be external factors not covered in this simulation, such as extreme weather or unexpected grid outages."
    
    elif user_query == "Summarize the simulation results.":
        return (
            "Here's a quick summary:\n\n"
            f"- We generated **{kpis.get('Total PV Generation', 'N/A')}** and faced a demand of **{kpis.get('Total Load Demand', 'N/A')}**.\n"
            f"- We successfully met **{kpis.get('Operational Resilience', 'N/A')}** of the demand.\n"
            f"- The overall system health was rated at **{overall_health:.0f}%**."
        )

    else:
        return "I'm sorry, I can only answer the pre-defined questions for this demo."