const form = document.getElementById("ask-form");
const questionBox = document.getElementById("question");
const answerBox = document.getElementById("answer");

form.addEventListener("submit", async (event) => {
  event.preventDefault(); // stop the page from reloading

  const response = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: questionBox.value }),
  });

  const data = await response.json();
  console.log(data);
  answerBox.textContent = data.answer || data.detail;
  (data.sources || []).forEach((item, index) => {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    const text = document.createElement("p");

    summary.textContent = `[${index + 1}] ${item.section || item.source}`;
    text.textContent = item.text;

    details.append(summary, text);
    answerBox.append(details);
  });  
});