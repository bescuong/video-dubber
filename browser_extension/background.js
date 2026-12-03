const BRIDGE_URL = "http://127.0.0.1:19527/enqueue";

async function sendUrlWithCookies(targetUrl) {
  if (!targetUrl || !targetUrl.startsWith("http")) return { ok: false, error: "Liên kết không hợp lệ" };
  let cookies = [];
  try {
    cookies = await chrome.cookies.getAll({ url: targetUrl });
  } catch (e) {
    cookies = [];
  }
  const resp = await fetch(BRIDGE_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url: targetUrl, cookies })
  });
  return await resp.json();
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "vd-send-link",
    title: "🎬 Tải & Dịch bằng Video Dubber Studio",
    contexts: ["page", "link", "video", "image"]
  });
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  const url = info.linkUrl || info.srcUrl || info.pageUrl || (tab && tab.url) || "";
  try {
    await sendUrlWithCookies(url);
  } catch (e) {
    console.warn("Video Dubber Studio chưa mở:", e);
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg && msg.type === "SEND_URL") {
    sendUrlWithCookies(msg.url)
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true;
  }
});
