from django.shortcuts import render

from .extraction import classify_message, extract_names


def index(request):
    """Show the text box where the user pastes/enters an email message."""
    return render(request, "emailapp/index.html")


def result(request):
    """Extract sender/receiver names and classify the submitted email."""
    raw_message = request.POST.get("email_message", "") if request.method == "POST" else ""
    text = raw_message.strip()

    sender_name, receiver_name = extract_names(text)
    classification, reason, method = classify_message(text)

    context = {
        "sender_name": sender_name,
        "receiver_name": receiver_name,
        "classification": classification,
        "reason": reason,
        "method": method,
    }
    return render(request, "emailapp/result.html", context)
