JsonFileQueries:
{
  "general_info": {
    "Welcome_message":"Welcome! Are you interested in investing or applying for a loan?",
    "app's purpose": "Our platform connects investors and borrowers for Islamic-compliant financing.",
    "working of the app": "Borrowers apply for financing, and investors fund them. Returns are shared based on Murabaha principles.",
    "platform_security":"Our platform uses secure encryption and follows data protection laws to keep your information safe.",
    "customer_support":"You can contact our support team via email at support@example.com or call 123-456-7890.",
    "Information_required":"The following informations are required to apply for loan:Person's name,email,contact number,ID Proof number(any thing like aadhaar,PAN,DL...etc),Passport photo,bank account no.",
    "languages_supported": "Our platform supports English, Hindi,Tamil and Arabic. More languages will be added soon.",
    "mobile_devices_supported": "You can use our services via our mobile app, available on iOS and Android.",
    "fees_and_charges": "We do not charge registration fees. Small transaction fees may apply during investments or withdrawals.",
    "registration": "Click 'Sign Up' on our website, fill in the form, and verify your email.",
    "mode_of_contact": "You can reach us via live chat on our website, email support@example.com, or call our hotline."

  },
  "investor": {
    "Investing":"Great! You can start with as little as ₹5,000. Would you like to know about the process?",
    "how_to_invest": "Go to the 'Invest' section and choose an opportunity.",
    "minimum_amount": "The minimum investment amount is ₹5,000.",
    "investment_return": "You can track returns in your dashboard under 'My Investments'.",
    "investment_risks":"All investments carry some risk. Please review our risk disclosures before investing.",
    "withdrawal_process":"You can request withdrawal of your investment returns via the dashboard. Withdrawals are processed within 5 business days.",
    "investment_duration":"Investment durations vary depending on the opportunity. Typical terms range from 6 to 24 months.",
    "early_withdrawal": "Early withdrawal is allowed in certain cases but may reduce your returns.",
    "tax_information": "Investment returns may be subject to local tax laws. Please consult your tax advisor.",
    "risk_management": "We perform due diligence on all borrowers to minimize investor risk.",
    "tracking_investment": "You can track your investments through the 'My Portfolio' section in your dashboard."

  },
  "borrower": {
    "how_to_apply_for_loan": "Register and submit the loan application with required documents.",
    "required_documents_for_financing": "You need ID proof, income proof, and bank statements.",
    "loan_eligibility":"To be eligible, you must be a resident, have a steady income, and pass our credit checks.",
    "loan_interest_rate":"Our loans comply with Islamic financing principles, so there is no interest charged.",
    "loan_status_tracking":"You can track your loan application status in your account dashboard.",
    "loan_processing_time": "Loan applications are processed within 3-5 business days.",
    "loan_repayment_methods": "You can repay using bank transfer, UPI, or our partner payment gateways.",
    "loan_extension": "You can request an extension by contacting support before your due date."
  },
  "tracking": {
    "repayment_due": "Repayments are due monthly. Check your dashboard for exact dates.",
    "late_payment":"Late payments may incur penalties as per your agreement. Please check your dashboard for details.",
    "account_statement":"You can track your loan application status in your account dashboard.",
    "how_to_download_statement": "Go to your account dashboard, select 'Statements', and click 'Download PDF'.",
    "due_date_reminder": "We send SMS and email reminders 3 days before your repayment is due."
  },
  "FAQ": {
    "what_is_murabaha": "Murabaha is a Shariah-compliant contract where profit is pre-agreed.",
    "missing_repayments": "Missing repayments may lead to penalties or suspension of account.",
    "how_to_reset_password":"To reset your password, click on 'Forgot Password' on the login page and follow the instructions.",
    "account_closure":"To close your account, please contact customer support with your request.",
    "privacy_policy":"You can read our privacy policy on the website under 'Legal' section.",
    "how_to_update_profile": "You can update your profile by logging into your account and selecting 'Profile Settings'.",
    "is_platform_shariah_certified": "Yes, our platform is certified by recognized Shariah scholars.",
    "how_to_change_bank_account": "Please contact support with your new bank account details for verification."

  }
}

Code:
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import json
from sentence_transformers import SentenceTransformer,util

app=FastAPI()

with open("knowledge_base.json") as f:
    kb=json.load(f)

user_context={}

class ChatRequest(BaseModel):
    message:str
    session_id:Optional[str]=None

model = SentenceTransformer("all-MiniLM-L6-v2")

knowledge_pairs=[]
for intent,qa in kb.items():
    for q,a in qa.items():
        text=f"{q}::{a}"
        emb=model.encode(text,convert_to_tensor=True)
        knowledge_pairs.append((emb,a))

def get_semantic_response(message:str):
    query_emb=model.encode(message,convert_to_tensor=True)

    best_score=-1
    best_answer=None

    for emb,ans in knowledge_pairs:
        score=util.pytorch_cos_sim(query_emb,emb).item()
        if score>best_score:
            best_score=score
            best_answer=ans

    if best_score<0.5:
        return "Sorry I couldn't understand your question,Can u rephrase it?"
    return best_answer
    
@app.post("/Chat")
async def chat_endpoint(Chat_req:ChatRequest):
    user_msg=Chat_req.message
    session=Chat_req.session_id or "default"

    context=user_context.get(session,[])
    response=get_semantic_response(user_msg)

    context.append({"user":user_msg,"bot":response})
    user_context[session]=context[-5:]

    return {"response":response}

    Sample outputs:
    
1)How the platform security is handled?
{
  "response": "Our platform uses secure encryption and follows data protection laws to keep your information safe."
}

2)How the customer support is provided?
{
  "response": "You can contact our support team via email at support@example.com or call 123-456-7890."
}

3)what are the necessary documents required?
{
  "response": "You need ID proof, income proof, and bank statements."
}

4)what are the informations required to fill the application?
{
  "response": "The following informations are required to apply for loan:Person's name,email,contact number,ID Proof number(any thing like aadhaar,PAN,DL...etc),Passport photo,bank account no."
}

5)which kind of languages are supported by this app?
{
  "response": "Our platform supports English, Hindi,Tamil and Arabic. More languages will be added soon."
}

6)which devices are supported by this app?
{
  "response": "You can use our services via our mobile app, available on iOS and Android."
}

7)how much fees does it cost?
{
  "response": "We do not charge registration fees. Small transaction fees may apply during investments or withdrawals."
}

8)how to register?
{
  "response": "Click 'Sign Up' on our website, fill in the form, and verify your email."
}

9)how to contact you?
{
  "response": "You can reach us via live chat on our website, email support@example.com, or call our hotline."
}

10)how do we contact you?
{
  "response": "You can reach us via live chat on our website, email support@example.com, or call our hotline."
}

11)how the investment process is done?
{
  "response": "Go to the 'Invest' section and choose an opportunity."
}

12)how much amount i can invest?
{
  "response": "The minimum investment amount is â‚¹5,000."
}

13)how to track investments?
{
  "response": "You can track your investments through the 'My Portfolio' section in your dashboard."
}

14)how to track investment returns?
{
  "response": "You can track returns in your dashboard under 'My Investments'."
}

15)how to manage risks in investments?
{
  "response": "All investments carry some risk. Please review our risk disclosures before investing."
}

16)explain about the management of risks in investment.
{
  "response": "All investments carry some risk. Please review our risk disclosures before investing."
}

17)how long is the investment duration?
{
  "response": "Investment durations vary depending on the opportunity. Typical terms range from 6 to 24 months."
}

18)give me the time period for an investment.
{
  "response": "Investment durations vary depending on the opportunity. Typical terms range from 6 to 24 months."
}

19)is withdrawal allowed?
{
  "response": "Early withdrawal is allowed in certain cases but may reduce your returns."
}

20)how the withdrawal is did?
{
  "response": "You can request withdrawal of your investment returns via the dashboard. Withdrawals are processed within 5 business days."
}

21)give me the information about the tax.
{
  "response": "Investment returns may be subject to local tax laws. Please consult your tax advisor."
}

22)how the loan is applied?
{
  "response": "Register and submit the loan application with required documents."
}

23)give me the procedure for loan application.
{
  "response": "Register and submit the loan application with required documents."
}

24)give me the eligibility criteria for loan.
{
  "response": "To be eligible, you must be a resident, have a steady income, and pass our credit checks."
}

25)who can apply for loan?
{
  "response": "To be eligible, you must be a resident, have a steady income, and pass our credit checks."
}

26)give me the rate of interest for loan.
{
  "response": "Our loans comply with Islamic financing principles, so there is no interest charged."
}

27)what are the methods in repaying of a loan?
{
  "response": "You can repay using bank transfer, UPI, or our partner payment gateways."
}

28)In how many days the loan applications are processed?
{
  "response": "Loan applications are processed within 3-5 business days."
}

29)Can I request to exceed the due date for loan amount?
{
  "response": "You can request an extension by contacting support before your due date."
}

30)Is permission given to exceed the due date for loan amount?
{
  "response": "You can request an extension by contacting support before your due date."
}

31)How to track my repayments that are due?
{
  "response": "Repayments are due monthly. Check your dashboard for exact dates."
}

32)How to track my loan application status?
{
  "response": "You can track your loan application status in your account dashboard."
}

33)What happens if the payments are done late?
{
  "response": "Late payments may incur penalties as per your agreement. Please check your dashboard for details."
}

34)How the reminder for loan repayment is given before the due date?
{
  "response": "We send SMS and email reminders 3 days before your repayment is due."
}

35)how to download my account statement?
{
  "response": "Go to your account dashboard, select 'Statements', and click 'Download PDF'."
}

36)explain about murabaha.
{
  "response": "Murabaha is a Shariah-compliant contract where profit is pre-agreed."
}

37)what happens if the payments are missed?
{
  "response": "Missing repayments may lead to penalties or suspension of account."
}

38)is platform shariah a verified platform?
{
  "response": "Yes, our platform is certified by recognized Shariah scholars."
}

39)how can i reset password?
{
  "response": "To reset your password, click on 'Forgot Password' on the login page and follow the instructions."
}

40)how can i change my profile in this app?
{
  "response": "You can update your profile by logging into your account and selecting 'Profile Settings'."
}

41)how can i change my bank account in this app?
{
  "response": "Please contact support with your new bank account details for verification."
}

42)how can i close my account?
{
  "response": "To close your account, please contact customer support with your request."
}

43)how to check your privacy policies?
{
  "response": "You can read our privacy policy on the website under 'Legal' section."
}

44)how the password is reset?
{
  "response": "To reset your password, click on 'Forgot Password' on the login page and follow the instructions."
}

45)without the informations required can i able to register in this app?
{
  "response": "Click 'Sign Up' on our website, fill in the form, and verify your email."
}

46)I need to update my bank details.what are the various ways to update it?
{
  "response": "Please contact support with your new bank account details for verification."
}

47)I forgot my password and struggling and I can't able to login,what can I do?
{
  "response": "To reset your password, click on 'Forgot Password' on the login page and follow the instructions."
}

48)I Applied for loan yesterday, when will I know the status?
{
  "response": "Loan applications are processed within 3-5 business days."
}

49)I don't know hindi,is there any other languages supported apart from hindi?
{
  "response": "Our platform supports English, Hindi,Tamil and Arabic. More languages will be added soon."
}

50)what paperwork is required?
{
  "response": "You need ID proof, income proof, and bank statements."
}

51)I have some problems in family so I can't able to pay the loan amount on time.I need to extend the date of paying loan?
{
  "response": "You can request an extension by contacting support before your due date."
}

52)How the profile is updated?
{
  "response": "You can update your profile by logging into your account and selecting 'Profile Settings'."
}

53)How do I check how I am saving my money?
{
  "response": "You can track returns in your dashboard under 'My Investments'."
}

54)What happens if I pay late?
{
  "response": "Late payments may incur penalties as per your agreement. Please check your dashboard for details."
}

55)Need a loan, what's the process?
{
  "response": "To be eligible, you must be a resident, have a steady income, and pass our credit checks."
}

56)What's the smallest amount I can put in?
{
  "response": "The minimum investment amount is â‚¹5,000."
}

57)As an investor, how are borrowers verified?
{
  "response": "Borrowers apply for financing, and investors fund them. Returns are shared based on Murabaha principles."
}

58)As a borrower, how are my repayments tracked?
{
  "response": "You can track your loan application status in your account dashboard."
}

59)Forgot my password, what should I do?
{
  "response": "To reset your password, click on 'Forgot Password' on the login page and follow the instructions."
}

60)How can I reach customer service?
{
  "response": "You can contact our support team via email at support@example.com or call 123-456-7890."
}





