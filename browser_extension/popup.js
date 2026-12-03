let currentUrl = "";

chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
  if (tabs && tabs[0] && tabs[0].url) {
    currentUrl = tabs[0].url;
    document.getElementById("urlPreview").textContent = currentUrl;
  } else {
    document.getElementById("urlPreview").textContent = "Không lấy được URL của trang này.";
  }
});

document.getElementById("btnSend").addEventListener("click", () => {
  const st = document.getElementById("status");
  st.style.color = "#2563eb";
  st.textContent = "⏳ Đang gửi sang Video Dubber Studio...";
  chrome.runtime.sendMessage({ type: "SEND_URL", url: currentUrl }, (res) => {
    if (res && res.ok) {
      st.style.color = "#16a34a";
      st.textContent = "✔ Đã gửi liên kết kèm phiên đăng nhập!";
    } else {
      st.style.color = "#dc2626";
      st.textContent = "⚠ Hãy mở ứng dụng Video Dubber Studio trên máy trước!";
    }
  });
});
