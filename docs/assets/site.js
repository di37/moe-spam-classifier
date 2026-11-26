// The series' player: a card opens its video in a dialog, and links (#v=<YouTube id>) open one
// directly. Videos play from YouTube's privacy-enhanced domain, which sets no cookies until they
// play. Without JavaScript, every card is a plain link to the video on YouTube.
(() => {
  "use strict";

  const EMBED = "https://www.youtube-nocookie.com/embed/";
  const PLAYLIST = "PLJpLF56tWVVM"; // after a video ends, the series carries on to the next one
  const VIDEO_ID = /^[\w-]{11}$/;
  const ALLOW = "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; "
    + "picture-in-picture; web-share";

  const dialog = document.getElementById("player");
  if (!dialog) {
    return;
  }
  const screen = dialog.querySelector(".player-screen");
  const title = dialog.querySelector("#player-title");
  const meta = dialog.querySelector(".player-meta");
  const openLink = dialog.querySelector("[data-open]");
  const copyButton = dialog.querySelector("[data-copy]");
  const cards = [...document.querySelectorAll("a[data-video]")]
    .filter((card) => VIDEO_ID.test(card.dataset.video || ""));

  function frameFor(card) {
    const query = new URLSearchParams({ autoplay: "1", rel: "0", list: PLAYLIST });
    const frame = document.createElement("iframe");
    frame.src = `${EMBED}${card.dataset.video}?${query}`;
    frame.title = card.dataset.title || "YouTube video";
    frame.allow = ALLOW;
    frame.allowFullscreen = true;
    frame.referrerPolicy = "strict-origin-when-cross-origin";
    return frame;
  }

  function linkFor(card) {
    return `${location.origin}${location.pathname}#v=${card.dataset.video}`;
  }

  function play(card) {
    title.textContent = card.dataset.title;
    meta.textContent = card.dataset.meta;
    openLink.href = card.href;
    copyButton.textContent = "🔗 Copy link";
    copyButton.onclick = async () => {
      try {
        await navigator.clipboard.writeText(linkFor(card));
        copyButton.textContent = "✓ Link copied";
      } catch {
        copyButton.textContent = "Copy failed: use the address bar";
      }
    };
    screen.replaceChildren(frameFor(card));
    history.replaceState(null, "", `#v=${card.dataset.video}`);
    dialog.showModal();
  }

  function close() {
    screen.replaceChildren(); // stops the video
    if (location.hash.startsWith("#v=")) {
      history.replaceState(null, "", location.pathname);
    }
  }

  function opensElsewhere(event) {
    return event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey;
  }

  cards.forEach((card) => card.addEventListener("click", (event) => {
    if (opensElsewhere(event)) {
      return; // a new tab or window: YouTube opens as usual
    }
    event.preventDefault();
    play(card);
  }));
  dialog.querySelector("[data-close]").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", close);
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      dialog.close();
    }
  });

  const shared = location.hash.match(/^#v=([\w-]{11})$/);
  const card = shared && cards.find((c) => c.dataset.video === shared[1]);
  if (card) {
    card.scrollIntoView({ block: "center" });
    play(card);
  }
})();
