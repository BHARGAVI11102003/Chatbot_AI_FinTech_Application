JsonFileQueries:
[
  "Welcome! Our platform connects investors and borrowers for Islamic-compliant financing based on Murabaha principles.",
  "You can start with as little as ₹5,000. Would you like to know about the process?",
  "Borrowers can apply for financing by providing personal details such as name, email, contact number, ID proof (Aadhaar, PAN, DL, etc.), passport photo, and bank account number, while investors can start investing with as little as ₹5,000.",
  "The process is simple: register by clicking 'Sign Up' on our website, fill in the form, verify your email, and then access opportunities via the 'Invest' section or submit a loan application with the required documents.",
  "Our platform supports English, Hindi, Tamil, and Arabic (with more languages coming soon), and services are available via our iOS and Android mobile apps.",
  "We charge no registration fees, though small transaction fees may apply during investments or withdrawals.",
  "If you need to invest Go to the 'Invest' section and choose an opportunity.",
  "Investors can track investments and returns in their dashboard under 'My Investments' or 'My Portfolio'", 
  "Withdrawals are processed within 5 business days, and early withdrawals are allowed in certain cases but may reduce returns.",
  "All investments carry some risk. Please review our risk disclosures before investing.",
  "The minimum investment amount is ₹5,000.",
  "Investment durations vary depending on the opportunity. Typical terms range from 6 to 24 months.",
  "Investment returns may be subject to local tax laws. Please consult your tax advisor.",
  "We perform due diligence on all borrowers to minimize investor risk.",
  "You can track returns in your dashboard under 'My Investments'.",
  "You can request an extension for payment by contacting support before your due date.",
  "We send SMS and email reminders 3 days before your repayment is due.",
  "Borrowers must be residents with steady income, ID and income proof, and bank statements, and all applications are processed within 3-5 business days.",
  "Repayments are interest-free, due monthly, and can be made via bank transfer, UPI, or partner gateways, with SMS and email reminders sent before due dates. Late payments may incur penalties, but borrowers can request extensions by contacting support.",
  "Both borrowers and investors can download PDF statements, track applications or repayments through the dashboard, and update profile settings as needed.",
  "Our platform ensures security with encryption, complies with data protection laws, and is certified by recognized Shariah scholars.",
  "For assistance, you can reach us via live chat, email (support@example.com), or call our hotline at 123-456-7890.",
  "Murabaha is a Shariah-compliant contract where profit is pre-agreed.",
  "Missing repayments may lead to penalties or suspension of account.",
  "To reset your password, click on 'Forgot Password' on the login page and follow the instructions.",
  "To close your account, please contact customer support with your request.",
  "You can read our privacy policy on the website under 'Legal' section.",
  "You can update your profile by logging into your account and selecting 'Profile Settings'.",
  "Please contact support with your new bank account details for verification.",
  "Late payments may incur penalties as per your agreement. Please check your dashboard for details.",
  "You can track your loan application status in your account dashboard.",
  "You can change your registered mobile number or email from the 'Profile Settings' page.",
  "To update your residential address, submit valid proof of address in your account dashboard.Residential address should be as it is as in your Aadhaar Card.",
  "You can enable two-factor authentication for additional security.",
  "Your account will be locked after multiple failed login attempts; contact support to unlock it.",
  "You can link multiple bank accounts to your profile for easier repayments and withdrawals.",
  "Transactions are secured with end-to-end encryption.",
  "Instant notifications are sent for all deposits, withdrawals, and repayments.",
  "You can download your transaction history for any period as a PDF or CSV file.",
  "Our support team is available 24/7 via live chat and email.",
  "You can schedule a call with a loan officer to discuss complex financing queries.",
  "All complaints are logged and tracked in your account dashboard for transparency."
]



Code:
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import json
from sentence_transformers import SentenceTransformer,util

app=FastAPI()

with open("knowledge_base1.json") as f:
    kb=json.load(f)

user_context={}

class ChatRequest(BaseModel):
    message:str
    session_id:Optional[str]=None

model = SentenceTransformer("all-MiniLM-L6-v2")

knowledge_pairs = []
for text in kb:   
    emb = model.encode(text, convert_to_tensor=True)
    knowledge_pairs.append((emb, text))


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
    
1)Give me the eligibility criteria for loan application.
{
  "response": "Borrowers can apply for financing by providing personal details such as name, email, contact number, ID proof (Aadhaar, PAN, DL, etc.), passport photo, and bank account number, while investors can start investing with as little as â‚¹5,000."
}

2)How much amount I can initially invest?
{
  "response": "The minimum investment amount is â‚¹5,000."
}

3)How much amount I can initially invest?I would like to know the process.
{
  "response": "The minimum investment amount is â‚¹5,000."
}

4)What are the details required to apply for loan?
{
  "response": "Borrowers can apply for financing by providing personal details such as name, email, contact number, ID proof (Aadhaar, PAN, DL, etc.), passport photo, and bank account number, while investors can start investing with as little as â‚¹5,000."
}

5)I want to change my bank account and update my new bank account details.how can it be did?
{
  "response": "Please contact support with your new bank account details for verification."
}

6)How to invest amount?
{
  "response": "If you need to invest Go to the 'Invest' section and choose an opportunity."
}

7)I need to contact you for support.Is it possible?
{
  "response": "For assistance, you can reach us via live chat, email (support@example.com), or call our hotline at 123-456-7890."
}

8)How to track investments?
{
  "response": "You can track returns in your dashboard under 'My Investments'."
}

9)How to download my account statements?
{
  "response": "You can download your transaction history for any period as a PDF or CSV file."
}

10)Which languages are supported by the app?
{
  "response": "Our platform supports English, Hindi, Tamil, and Arabic (with more languages coming soon), and services are available via our iOS and Android mobile apps."
}

11)What are the repayment methods used in this app?
{
  "response": "Repayments are interest-free, due monthly, and can be made via bank transfer, UPI, or partner gateways, with SMS and email reminders sent before due dates. Late payments may incur penalties, but borrowers can request extensions by contacting support."
}

12)I can't able to pay amount on the actual date given.I need 2 days to extend my payment?
{
  "response": "You can request an extension for payment by contacting support before your due date."
}

13)How the murabaha principle is applied?
{
  "response": "Murabaha is a Shariah-compliant contract where profit is pre-agreed."
}

14)What happens if the payments are late?
{
  "response": "Late payments may incur penalties as per your agreement. Please check your dashboard for details."
}

15)How to track my status of loan?
{
  "response": "You can track your loan application status in your account dashboard."
}

16)In which mode of contact reminder is sent for loan repayment?
{
  "response": "We send SMS and email reminders 3 days before your repayment is due."
}

17)In which mode of contact remainder is sent for loan repayment?
{
  "response": "Repayments are interest-free, due monthly, and can be made via bank transfer, UPI, or partner gateways, with SMS and email reminders sent before due dates. Late payments may incur penalties, but borrowers can request extensions by contacting support."
}

18)what happens if the payments are missed?
{
  "response": "Missing repayments may lead to penalties or suspension of account."
}

19)I am interested in investing amounts.Initially how much amount I can invest?
{
  "response": "If you need to invest Go to the 'Invest' section and choose an opportunity."
}

20)In which dashboard I can add profile?
{
  "response": "You can update your profile by logging into your account and selecting 'Profile Settings'."
}

21)How many business days does loan processing take?
{
  "response": "Borrowers must be residents with steady income, ID and income proof, and bank statements, and all applications are processed within 3-5 business days."
}

22)What do I do if I forget my password?
{
  "response": "To reset your password, click on 'Forgot Password' on the login page and follow the instructions."
}

23)What is Murabaha?
{
  "response": "Murabaha is a Shariah-compliant contract where profit is pre-agreed."
}

24)What kind of risks are involved in investing?
{
  "response": "All investments carry some risk. Please review our risk disclosures before investing."
}

25)In which dashboard can I change my phone number?
{
  "response": "You can change your registered mobile number or email from the 'Profile Settings' page."
}

26)If I need to secure my password how the security can be provided?
{
  "response": "You can enable two-factor authentication for additional security."
}

27)Can I change my house address?
{
  "response": "To update your residential address, submit valid proof of address in your account dashboard.Residential address should be as it is as in your Aadhaar Card."
}

28)I forgot the login details and I am entering the unknown details to login.
{
  "response": "To reset your password, click on 'Forgot Password' on the login page and follow the instructions."
}

29)I have more than 2 bank accounts in different banks.but I need to import it in the app?
{
  "response": "You can link multiple bank accounts to your profile for easier repayments and withdrawals."
}

30)I have more than 2 bank accounts in different banks.but I need to add it in the app.
{
  "response": "You can link multiple bank accounts to your profile for easier repayments and withdrawals."
}

31)If I need help then how to contact the team.how much time period our support team is available?
{
  "response": "Our support team is available 24/7 via live chat and email."
}

32)I have more than 2 bank accounts in different banks.but I need to connect it in the app.
{
  "response": "You can link multiple bank accounts to your profile for easier repayments and withdrawals."
}

33)I don't know the login details and I gave the unknown details.What happens now?
{
  "response": "Your account will be locked after multiple failed login attempts; contact support to unlock it."
}

34)I deposited money from my bank account,withdrawed and repayed amounts through bank accounts.But is there any messages sent to the person after doing these process?
{
  "response": "Instant notifications are sent for all deposits, withdrawals, and repayments."
}

35)I complained about my bank accounts that are being used by other people without my knowledge.Is the complained datas safe?
{
  "response": "All complaints are logged and tracked in your account dashboard for transparency."
}

36)Is it possible to know about the investments that happened previously?
{
  "response": "You can track returns in your dashboard under 'My Investments'."
}

37)I want to know how small an investment can be made on the platform.
{
  "response": "The minimum investment amount is â‚¹5,000."
}

38)What do users usually invest first?
{
  "response": "If you need to invest Go to the 'Invest' section and choose an opportunity."
}

39)Can you explain what steps a borrower goes through to get financing?
{
  "response": "You can schedule a call with a loan officer to discuss complex financing queries."
}

40)What should someone have in their records to apply for loan?
{
  "response": "Borrowers can apply for financing by providing personal details such as name, email, contact number, ID proof (Aadhaar, PAN, DL, etc.), passport photo, and bank account number, while investors can start investing with as little as â‚¹5,000."
}

41)Is there any criteria for loan application.
{
  "response": "Borrowers must be residents with steady income, ID and income proof, and bank statements, and all applications are processed within 3-5 business days."
}

42)What should a borrower expect if they miss a repayment?
{
  "response": "Missing repayments may lead to penalties or suspension of account."
}

43)Are there any penalties or notifications for overdue payments?
{
  "response": "Late payments may incur penalties as per your agreement. Please check your dashboard for details."
}

44)I’d like to know the different languages in which users can interact in.
{
  "response": "Our platform supports English, Hindi, Tamil, and Arabic (with more languages coming soon), and services are available via our iOS and Android mobile apps."
}

45)Are there plans to add more languages to the platform?
{
  "response": "Our platform supports English, Hindi, Tamil, and Arabic (with more languages coming soon), and services are available via our iOS and Android mobile apps."
}

46)What’s the procedure for linking a new bank account?
{
  "response": "Please contact support with your new bank account details for verification."
}

47)What's the smallest amount of capital one can commit?,Is there a floor for starting an investment?
{
  "response": "The minimum investment amount is â‚¹5,000."
}

48)How can I monitor the performance and earnings of my portfolio?
{
  "response": "You can track returns in your dashboard under 'My Investments'."
}

49)How long does it typically take to get my money out?
{
  "response": "Withdrawals are processed within 5 business days, and early withdrawals are allowed in certain cases but may reduce returns."
}

50)What is the specific time period for finance opportunities?
{
  "response": "Investment durations vary depending on the opportunity. Typical terms range from 6 to 24 months."
}

51)How much fees is associated with adding funds or removing funds?
{
  "response": "We charge no registration fees, though small transaction fees may apply during investments or withdrawals."
}

52)Will my earnings on this platform affect my local tax obligations?
{
  "response": "Investment returns may be subject to local tax laws. Please consult your tax advisor."
}

53)Is there a charge for signing up?
{
  "response": "We charge no registration fees, though small transaction fees may apply during investments or withdrawals."
}

54)Are the monthly payments fixed without compounding charges?
{
  "response": "Repayments are interest-free, due monthly, and can be made via bank transfer, UPI, or partner gateways, with SMS and email reminders sent before due dates. Late payments may incur penalties, but borrowers can request extensions by contacting support."
}

55)How is the profit calculated in murabaha structure?
{
  "response": "Murabaha is a Shariah-compliant contract where profit is pre-agreed."
}

56)What's the typical time required for loan review process?
{
  "response": "Borrowers must be residents with steady income, ID and income proof, and bank statements, and all applications are processed within 3-5 business days."
}

57)How do new users get access to the investment/borrowing features?
{
  "response": "The process is simple: register by clicking 'Sign Up' on our website, fill in the form, verify your email, and then access opportunities via the 'Invest' section or submit a loan application with the required documents."
}

58)Where do I find a summary of my capital growth?
{
  "response": "You can track returns in your dashboard under 'My Investments'."
}

59)How fast I will hear back about my application's approval?
{
  "response": "You can track your loan application status in your account dashboard."
}

60)what are the first steps to join the platform for new users.
{
  "response": "The process is simple: register by clicking 'Sign Up' on our website, fill in the form, verify your email, and then access opportunities via the 'Invest' section or submit a loan application with the required documents."
}

61)can I request an adjustment to my repayment schedule?
{
  "response": "We send SMS and email reminders 3 days before your repayment is due."
}

62)What channels are available for users to make my monthly payments?
{
  "response": "Repayments are interest-free, due monthly, and can be made via bank transfer, UPI, or partner gateways, with SMS and email reminders sent before due dates. Late payments may incur penalties, but borrowers can request extensions by contacting support."
}

63)What does the platform ensure I don't forget a payment date?
{
  "response": "Late payments may incur penalties as per your agreement. Please check your dashboard for details."
}

64)can I access this app in smartphone?
{
  "response": "Our platform supports English, Hindi, Tamil, and Arabic (with more languages coming soon), and services are available via our iOS and Android mobile apps."
}

65)Which is the best way to get in touch with the team?
{
  "response": "Our support team is available 24/7 via live chat and email."
}

66)How is the confidentiality of my personal and transaction data protected?
{
  "response": "Transactions are secured with end-to-end encryption."
}

67)What security protocols are implemented to prevent unauthorized access to my account?
{
  "response": "You can enable two-factor authentication for additional security."
}

68)What's the procedure for providing a new proof of residency?
{
  "response": "To update your residential address, submit valid proof of address in your account dashboard.Residential address should be as it is as in your Aadhaar Card."
}

69)What is the procedure for permanently deactivating my account?
{
  "response": "To close your account, please contact customer support with your request."
}

70)What's the core religious contract used for financing and who certifies it?
{
  "response": "Welcome! Our platform connects investors and borrowers for Islamic-compliant financing based on Murabaha principles."
}

71)I need to get to know whether the app is safe or not for managing databases of my transaction history.
{
  "response": "You can download your transaction history for any period as a PDF or CSV file."
}

72)What are the necessary records should a borrower have inorder to fill the loan application form?
{
  "response": "Borrowers must be residents with steady income, ID and income proof, and bank statements, and all applications are processed within 3-5 business days."
}
