from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama


class Agent:
    def __init__(self, medical_report=None, role=None, extra_info=None):
        self.medical_report = medical_report
        self.role = role
        self.extra_info = extra_info

        # Initialize the prompt
        self.prompt_template = self.create_prompt_template()

        # ✅ LOCAL AI MODEL (WORKS ON LOW RAM)
        self.model = ChatOllama(
            model="tinyllama",   # ← changed from gemma3:4b
            temperature=0
        )

    def create_prompt_template(self):
        if self.role == "MultidisciplinaryTeam":
            templates = f"""
Act like a multidisciplinary team of healthcare professionals.

You will receive reports from a Cardiologist, Psychologist, and Pulmonologist.

Task:
Review all reports and produce a list of 3 possible health issues.
For each issue, provide a short reason.

Return ONLY bullet points.

Cardiologist Report:
{self.extra_info.get('cardiologist_report', '')}

Psychologist Report:
{self.extra_info.get('psychologist_report', '')}

Pulmonologist Report:
{self.extra_info.get('pulmonologist_report', '')}
"""
        else:
            templates = {
                "Cardiologist": """
Act like a cardiologist.

Task:
Review cardiac workup including ECG, blood tests, Holter monitor, and echocardiogram.

Focus:
Identify subtle cardiac issues explaining symptoms.

Return ONLY:
- Possible causes
- Recommended next steps

Medical Report:
{medical_report}
""",
                "Psychologist": """
Act like a psychologist.

Task:
Provide psychological assessment.

Focus:
Identify anxiety, depression, trauma, or mental health concerns.

Return ONLY:
- Possible mental health issues
- Recommended next steps

Patient Report:
{medical_report}
""",
                "Pulmonologist": """
Act like a pulmonologist.

Task:
Provide pulmonary assessment.

Focus:
Identify respiratory issues like asthma, COPD, or infections.

Return ONLY:
- Possible respiratory issues
- Recommended next steps

Patient Report:
{medical_report}
"""
            }

            templates = templates[self.role]

        return PromptTemplate.from_template(templates)

    def run(self):
        print(f"{self.role} is running...")
        prompt = self.prompt_template.format(
            medical_report=self.medical_report
        )

        try:
            response = self.model.invoke(prompt)
            return response.content
        except Exception as e:
            print("Error occurred:", e)
            return None


# -------- Specialized Agents --------

class Cardiologist(Agent):
    def __init__(self, medical_report):
        super().__init__(medical_report, "Cardiologist")


class Psychologist(Agent):
    def __init__(self, medical_report):
        super().__init__(medical_report, "Psychologist")


class Pulmonologist(Agent):
    def __init__(self, medical_report):
        super().__init__(medical_report, "Pulmonologist")


class MultidisciplinaryTeam(Agent):
    def __init__(self, cardiologist_report, psychologist_report, pulmonologist_report):
        extra_info = {
            "cardiologist_report": cardiologist_report,
            "psychologist_report": psychologist_report,
            "pulmonologist_report": pulmonologist_report
        }
        super().__init__(role="MultidisciplinaryTeam", extra_info=extra_info)
