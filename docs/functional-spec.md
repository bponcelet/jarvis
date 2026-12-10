# Jarvis — Functional Specification

Version 1.1 · December 3, 2026 · Owner: Ben

> English translation and consolidation of the original French *cahier des charges*. Implementation details live in the [technical specification](technical-spec.md), which prevails wherever the two differ.

## 1. Vision and goals

Jarvis is a family voice assistant that runs at home: one more member of the household, who helps plan the days, answers questions and takes part in family life. It recognises each person, adapts to their age and personality, and takes the initiative when it is useful.

Goals:

- **Voice assistant**: "OK Google"-style requests, spoken answers, web search and science questions for family debates.
- **Proactivity**: autonomous reminders (departure time based on traffic, appointments), morning and evening briefings, useful interventions during a conversation.
- **Family**: several users (parents, adults, children), each identified, with their own profile, memory and permissions.
- **Local first**: the brain, the voice and the memory stay at home; only precise tool calls leave the house.
- **Product later**: built first for Ben's own use, with the aim of turning it into a product, possibly shipped with its own hardware box.
- **Personality**: Jarvis has a character of its own that evolves with the family's style (see technical specification, section 8).
- **Multilingual**: each person is answered in their own language; French first, then English and Dutch.
- **User-chosen name**: each household names its assistant; "Jarvis" is only the default.

Starting point: development on the RTX 5090 laptop now; purchase of a large dedicated machine postponed while prices stay high (over €9,000 for 192 GB in December 2026).

## 2. Guiding principles

1. **The brain stays at home, tools may go out.** Voice, transcription, model, memory and profiles never leave the local network. External services only receive a minimal technical request ("travel time from A to B"), never audio or conversation context.
2. **Swappable model.** The whole system talks to an OpenAI-compatible API (`/v1/chat/completions`), served by Ollama, llama.cpp or vLLM. Moving from the laptop to the large machine means changing an address, nothing else.
3. **Everything is a plugin.** Each integration (calendar, routing, home automation, music…) is a declarative module, enabled globally or per profile. MCP is the reference format.
4. **Memory separate from the model.** Profiles and memories live in a local database, independent of the LLM: switching models loses nothing.
5. **Decoupled hardware.** The brain (server) and the ears (satellites) talk over the network; the code depends on neither Apple, AMD nor Nvidia.
6. **Product-minded from day one.** Multi-household, installable, no third-party code under a non-commercial license, privacy as a selling point.
7. **Honest about what it does.** Each action reports a verified result (done, unconfirmed, failed), never an assumed success.

## 3. Users, profiles and permissions

Each family member has a profile: voiceprint, age band, personal memory, connected accounts and permissions. Jarvis identifies the person by voice (later also by camera), loads their profile, then adapts tone, vocabulary and suggestions.

| Role | Example permissions | Personal accounts | Default style |
| --- | --- | --- | --- |
| Parent (admin) | Everything, profile management, approval of sensitive actions | Calendar, email, music, routing | Direct, complete |
| Adult | Shared tools and everyday home automation | Their own accounts | Direct, complete |
| Teen | Shared tools, limited home automation (lights, music) | Their accounts if a parent allows it | Nuanced, open to debate |
| Child | Questions, quizzes, reminders, music | None by default | Simple sentences, vivid explanations, content filters |
| Guest / unknown voice | General questions only | None | Neutral |

Rules:

- **Identification** by voiceprint (a few sentences recorded at enrolment). A voice is not proof of identity: any sensitive action (heating, purchases, email, security) requires approval on a parent's phone.
- **Evolving personal memory**: after each exchange, a small model extracts what matters (tastes, needs, way of speaking). No model retraining.
- **Transparency**: everyone can see and erase what Jarvis knows about them; parents manage the children's profiles.
- **Isolation**: one person's memory and accounts are never used to answer someone else.

## 4. Functional requirements

V1 targets what Ben would use from the first month; the rest comes once the base pipeline is reliable. F01–F20 come from the original specification; F21–F35 were added after the benchmark (section 11). Versions map to milestones: V1 is M0–M6, V2 is M7–M8, V3 is M9 and M11, and the product is M12; the milestone of each feature is in the [technical specification, section 17](technical-spec.md#17-scope-traceability).

| ID | Feature | Description | Version |
| --- | --- | --- | --- |
| F01 | Local wake word | The assistant's name is detected on the device; nothing is sent to the server before | V1 |
| F02 | Voice commands | Transcription, understanding, spoken answer, French first | V1 |
| F03 | Speaker recognition | Identifies who is speaking and loads their profile | V1 |
| F04 | Questions and web search | Sourced answers for debates (e.g. the speed of light) | V1 |
| F05 | Offline encyclopedia | Local Wikipedia to answer without internet | Postponed (2026-12-10) |
| F06 | Calendar and reminders | Reads authorised calendars, "leave in 10 minutes" reminders based on traffic | V1 |
| F07 | Morning briefing | Calendar, weather, reminders, personalised per member | V1 |
| F08 | Profiles and permissions | Roles, personal accounts, parental approval | V1 |
| F09 | Personal memory | Learns tastes, needs, way of speaking; viewable and erasable | V1 |
| F10 | Age adaptation | Tone, vocabulary, content filters based on the profile | V1 (content filters, register), V2 (full) |
| F11 | "Make me think" mode | For children: a question before the answer | V2 |
| F12 | Routines and quiet hours | "When / what" rules set by voice, silence at night | V1 |
| F13 | Home automation | Home Assistant: lights, heating, EV charger, pool | V2 |
| F14 | Evening recap | Who has what tomorrow, what to prepare, weather | V2 |
| F15 | Family quiz | Questions adapted to each person's age, with scores | V2 |
| F16 | Conversation listening | Spontaneous interventions, one room only, enabled by the family | V2 |
| F17 | Vision | Camera: recognise who comes in, objects shown, "your keys are on the table" | V3 |
| F18 | Holographic face | Animated face synchronised with the voice, looking at the person speaking (add-on module) | V3 |
| F19 | Ambiances | Lights and music for the moment (film, dinner, wake-up) | V3 |
| F20 | Background tasks | Long research while the conversation continues, report announced | V3 |
| F21 | Fluid conversation | Call Jarvis by name mid-sentence, follow up without the wake word, interrupt it by speaking | V1 (follow-up, barge-in), V2 (name mid-sentence) |
| F22 | Fast path | Simple commands (light, timer) handled without the LLM | V1 |
| F23 | Streamed voice | Jarvis starts speaking as soon as the first words are generated | V1 |
| F24 | Timers, alarms, wake-ups | Named and per person ("pasta timer") | V1 |
| F25 | Shared lists | Groceries, tasks, filled by voice by everyone | V1 |
| F26 | Messages between members | "Tell Mum that…", delivered when Jarvis recognises the person; house-wide announcements | V1 |
| F27 | Autonomy governance | Per action type: allow, ask or forbid; log of everything Jarvis did; "Jarvis, stop everything" freezes all | V1 |
| F28 | Microphone mute button | Physical button cutting the microphones, with indicator | V1 (satellite), V3 (box) |
| F29 | Evaluation suite | French test phrases replayed on every model change | V1 |
| F30 | Mobile app or messaging | Talk to Jarvis away from home, receive reminders and approval requests | V1 (Telegram), V2 (app) |
| F31 | Family organisation | Weekly menus respecting dietary constraints, chores with playful tracking, activities and car-pooling | V2 |
| F32 | Event-triggered conversations | "The garage door has been open for 20 minutes, shall I close it?" | V2 |
| F33 | Better memory hygiene | A new fact replaces the old one, gradual forgetting, sensitive data masked, household memory separate from personal memories | V1 |
| F34 | Room context | Each satellite knows where it is ("turn on the light" means this room) | V2 |
| F35 | Multiple languages | Jarvis answers in the person's language | Architecture in V1, languages in V2 |

Proactive behaviour: Jarvis only speaks up when the information is useful now, respects quiet hours and does not bring back a topic already handled. Besides the wake word, it has three triggers of its own: events, routines and (V2) conversation listening; "Jarvis, not now" teaches it when to stay silent.

## 5. Tools and integrations

Two levels: household tools are shared by the whole family (with reduced permissions for children); anything personal is connected profile by profile. A shared family calendar is visible to all; private calendars stay with their owner.

| Tool | Level | Leaves the house? | What leaves | Version |
| --- | --- | --- | --- | --- |
| Web search (self-hosted SearXNG) | Shared | Yes | The search query only | V1 |
| Offline Wikipedia (Kiwix) | Shared | No | Nothing | Postponed (2026-12-10) |
| Weather | Shared | Yes | The house's location | V1 |
| Calendar (Google, Outlook, iCloud) | Personal + family | Yes | Access to the authorised account | V1 |
| Routing and traffic | Personal | Yes | Origin and destination | V1 |
| Email | Personal | Yes | Access to the authorised account | V2 |
| Music (Spotify, radio) | Personal or shared | Yes | Playback commands | V2 |
| News | Shared | Yes | Followed topics | V2 |
| Home automation (Home Assistant: EV charger, heat pump, pool, lights) | Shared, per-role permissions | No | Nothing | V2 |
| Home energy scheduling: charge the car, run the heat pump and pool when power is cheap or solar is available, whatever the brands (through Home Assistant) | Shared | Optional | Tariff queries only | V2 |
| Groceries, parcels, read-only banking | Personal | Yes | Depends on the service | V3 |

Each plugin declares its tools, the data it sends and the permission level required; the admin interface shows the family what leaves the house, and where to. Retrieved content (web pages, emails) is treated as data, never as instructions.

## 6. Architecture overview

A central server does all the heavy work; satellites only capture and play back the voice; plugins connect Jarvis to the rest of the world. The orchestrator is the core: it receives the sentence and the speaker's identity, loads their profile and permissions, queries the model, calls the allowed tools and sends the answer to speech synthesis. A routine engine runs continuously for proactivity, within quiet hours.

Full architecture, services, contracts and data model: see the [technical specification](technical-spec.md).

## 7. Hardware

The project starts on existing hardware; the large machine and the designed satellite come later, without changing the software.

| Item | Phase | Role | Configuration | Notes |
| --- | --- | --- | --- | --- |
| RTX 5090 laptop (24 GB VRAM), Windows | Development, V1 | Full server: STT, LLM, TTS, speaker recognition | 24–27B model in 4-bit | Not designed to run 24/7 (noise, heat, power) |
| Secondary PC (older GeForce, model to confirm) | Development | Supporting services: SearXNG, Kiwix, Home Assistant | — | Too limited for the main model |
| V1 satellite | V1 | Ears and voice of the open living area | Raspberry Pi 5, ReSpeaker 4-mic array (USB), quality speaker | Centre of the space, raised; echo cancellation and beamforming |
| Target server | Later | Permanent brain of the house | Unified-memory mini-PC with 128–192 GB (e.g. AMD Ryzen AI Max) or equivalent | Purchase postponed; code is hardware-independent |
| Designed hologram box | V3 / add-on | Jarvis's face in the living room | See section 10 | — |

Camera: physical shutter or visible LED when active, no video recorded, only one-off analyses. The Raspberry Pi detects presence and tracks faces; recognition and scene understanding run on the server.

## 8. Security, privacy and quality

**Privacy**

- No audio leaves the house; no audio is kept after transcription.
- Nothing is sent to the server before the wake word. Continuous listening (V2) stays limited to one room, enabled by the family, filtered on the satellite by voice activity detection.
- Camera: visible indicator, physical shutter, no video recording.
- Profiles, memories and access tokens encrypted on the server; each member can view and erase their data.

**Security**

- Sensitive actions confirmed on a parent's phone; the model can never approve an irreversible action itself.
- External content (web pages, emails, documents) isolated as data; an instruction found inside is flagged, not executed.
- Agents reading the web have no access to family memory.
- Services exposed on the local network only.

**Performance and quality**

- Latency from end of sentence to start of answer: under 2 s for a simple question, under 4 s with a tool call.
- Capture a normal voice anywhere in the open living room, dining room and kitchen, with TV or extractor hood running.
- Low network load: only requests after the wake word reach the server.
- Automatic recovery after a power or network cut, without losing profiles or routines.

Measurable targets: technical specification, section 12.

## 9. Roadmap, inspirations, risks

**Stages**

1. **Base on the laptop (prototype, M0–M2)**: voice pipeline, orchestrator, first tools — a usable prototype within the first week.
2. **Family V1 (M3–M6, February 15, 2027)**: satellite in the living area, speaker recognition, profiles and permissions, calendar, departure reminders, morning briefing, routines, web search (local Wikipedia postponed on 2026-12-10), personal memory, evolving personality, Telegram, and the state stream the face will use.
3. **V2 (M7–M8)**: home automation through Home Assistant with energy scheduling, full age adaptation, "make me think" mode, quizzes, evening recap, family organisation, conversation listening, English and Dutch, mobile app with calls.
4. **Dedicated server (M10)**: move to a large-memory machine when prices drop; only the backend profile and server address change.
5. **V3 (M9, M11)**: face add-on and hologram box (variant A or B, section 10) with camera; then vision on request, ambiances, background tasks.
6. **Product (M12)**: guided installation, multi-household management, assistant name chosen by each family, packaged hardware box, presentation website.

Dated milestones: technical specification, section 15.

**Ideas taken from Mark-LVII** (inspiration only: CC BY-NC 4.0 license, no code reused)

- A single "when / what" routine engine, adjustable by voice, with quiet hours and handling of delays.
- Verified tool results: done, unconfirmed, failed.
- External content tagged as untrusted data.
- A reduced tool budget for small local models.
- Background tasks resumed after restart, with citations checked in code.
- Confirmation of irreversible actions issued by the interface, not by the model.

**Risks**

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Poor audio capture in a large open space | Jarvis does not hear, or mistakes the person | Dedicated mic array, on-site test before adding a second one |
| Small models unreliable at tool calling | Failed actions or wrong tool | Tool budget, comparative tests, result verification |
| Annoying spontaneous interventions | The family turns the feature off | Usefulness threshold, quiet hours, family settings, "not now" learning |
| Voice spoofing by a child | Unauthorised action | Parental approval on phone for any sensitive action |
| Open-source component licenses | Commercial blocker | Check every license before integrating (notably speech synthesis and wake word) |
| Price of large-memory hardware | Dedicated server delayed | Hardware-independent development, swappable model |

## 10. Hologram box prototype

The 3D face is an **add-on module** for the server, built after V1. The gateway API already exposes the states (listening, thinking, speaking) and the spoken text it will need.

### Variant A — Pepper's ghost box

A block of brushed aluminium with generously rounded corners, about 24 × 20 × 30 cm, in the spirit of an Apple object. A large black glass panel takes up the upper front: the face floats in a dark chamber. The lower part is micro-perforated for the speaker; the top carries the microphones. Starting dimensions, to be adjusted to the screen actually chosen.

**Optical principle (Pepper's ghost).** The screen is mounted on the ceiling of the chamber, facing down. A semi-reflective pane, low at the front and high at the back, reflects its image towards the viewer. Since the box is usually seen from above, the screen stays hidden in the ceiling and only the face is visible. With a matte black background, only lit pixels reflect: the face seems to float in the middle of the box.

![Variant A, three-quarter view from above](images/box-a-three-quarter.jpg)

![Variant A, front view](images/box-a-front.jpg)

| Part | Proposed component | Role |
| --- | --- | --- |
| Local brain | Raspberry Pi 5 (8 GB), active cooling | Wake word, face animation, presence detection, Wyoming link to the server |
| Screen | 7-inch IPS HDMI screen, as bright as possible, mounted on the ceiling facing down | Source of the face image |
| Pane | Semi-reflective glass or acrylic (teleprompter type) | 45° reflection, transparent for the camera |
| Front | Smoked glass | Hides the inside, boosts contrast |
| Microphones | ReSpeaker 4-mic array, under the perforated top | Capture across the whole open space |
| Light | LED line at the foot of the glass | Shows listening, thinking, speaking, camera active |
| Camera | Pi Camera Module 3 wide-angle, in the glass band, with shutter | Presence, gaze tracking, one-off analyses |
| Sound | 3-inch full-range speaker + small amplifier, behind micro-perforated aluminium | Jarvis's voice clear across the room |
| Enclosure | Anodised brushed aluminium (machined or folded), matte black inside; 3D-printed prototype | Living-room look, absorbs stray reflections |

**Face states**

| State | Face | Light |
| --- | --- | --- |
| Idle | Barely visible outline, slow breathing | Off |
| Listening | Eyes open, looking at the person speaking | Steady colour |
| Thinking | Gaze turns away, slight pulse | Slow rotation |
| Speaking | Mouth synchronised with the voice | Pulses with the voice |
| Camera active | Unchanged | Permanent red dot |

**To validate on the prototype**: screen brightness (a 45° reflection loses a lot of light in a bright room); viewing distance from the sofa to the kitchen; Pi fan noise, which must stay inaudible.

### Variant B — cylindrical screen

The face is shown on a flexible screen wrapped into a cylinder, but it is not drawn on the surface: it is modelled in 3D at the centre of the cylinder. The screen shows what one would see through it from the person's position, located by the camera and the direction of the voice (head-coupled perspective). The face therefore seems to float inside, set back, and keeps its depth as people move. It turns to face whoever is speaking, and moves from one person to the other.

Format: a brushed aluminium cylinder, 12 cm in diameter and about 23 cm tall: micro-perforated base for the speaker, screen band under black glass in the middle, cap with microphones and camera on top.

![Variant B, three-quarter view](images/box-b-cylinder-three-quarter.jpg)

![Variant B, front view, face turned towards another person](images/box-b-cylinder-front.jpg)

| Option | Resolution | Coverage | Strengths | Limits |
| --- | --- | --- | --- | --- |
| Two 6.67-inch flexible AMOLED screens ([DFRobot](https://www.dfrobot.com/product-3113.html)) | 2400 × 1080 each, smartphone sharpness | About 320° around an 11 cm support (2 × 15.5 cm of active area) | Perfect blacks, very sharp, HDMI input: the Raspberry Pi 5 has two HDMI outputs | About $200 each, minimum bend radius not published, two seams at the back, 7 cm usable height |
| Rear projection in a frosted cylinder | The pico projector's, spread around | 360° with no seam | No seam, free height | Softer image, low contrast in a bright room, optics (conical mirror) to develop |
| Flexible LED matrix | Low (1.5–2.5 mm pitch) | 360° | Bright, cheap | Too coarse for a realistic face |

Proposed choice: the two flexible AMOLED screens, which solve the resolution problem of an LED matrix. The screen bends along its length, not its height ([CNX Software](https://www.cnx-software.com/2026/05/08/6-67-inch-flexible-amoled-display-works-with-raspberry-pi-lattepanda-sbc-hdmi/)), exactly what this use needs.

**To validate for this variant**

- Bend radius: the manufacturer publishes no minimum; confirm a 5.5 cm radius holds before ordering two.
- Seams: place them at the back; the animation avoids moving the face across them.
- 360° vision: a single front camera cannot see behind; plan a wide-angle camera on top or two to three cameras around.
- Depth effect: perfect for one person at a time, the one Jarvis tracks; others see a slightly distorted image. Head tracking must have no perceptible lag.

Sources: [DFRobot product page](https://www.dfrobot.com/product-3113.html), [CNX Software, May 2026](https://www.cnx-software.com/2026/05/08/6-67-inch-flexible-amoled-display-works-with-raspberry-pi-lattepanda-sbc-hdmi/).

## 11. Benchmark of Jarvis-like projects

None of the projects reviewed combines what Jarvis aims for: fully local, several family members recognised by voice, proactivity and a face. The gaps found (fluid conversation, practical family organisation, reaching Jarvis away from home) became F21–F35 in section 4.

| Project | Type | What we keep | License |
| --- | --- | --- | --- |
| [Home Assistant Assist](https://www.home-assistant.io/blog/2025/09/11/ai-in-home-assistant) | Local home-automation assistant | Home commands handled without the LLM, the rest handed to AI; conversation continues without wake word; conversations started by automations; streamed voice; one LLM per device that knows its room; camera image analysis; MCP | Apache 2.0 |
| [isair/jarvis](https://raw.githubusercontent.com/isair/jarvis/main/README.md) | Local voice assistant | Called by name anywhere in the sentence; browsable log and knowledge graph; sensitive information masked before storage; low-power mode; evaluation tests | Free for personal use, commercial on request |
| [vierisid/jarvis](https://github.com/vierisid/jarvis) | Self-hosted brain + desktop app | Scheduled or triggered workflows; per-action rules (allow, require approval, block) with audit log; emergency pause and stop; no action replayed on its own after restart; Telegram and Discord | Source-available, not open source |
| [HomeClaw](https://github.com/Jayphen/homeclaw) | Family agent | Per-person space and shared household knowledge; routines written in natural language; reminders; Telegram, WhatsApp, web; 40+ tools | MIT |
| [Home OS](https://htekdev.github.io/home-os-site/) | Household agents | Family coordination (activities, car-pooling, travel times); menus and grocery lists; task coach; bill reminders; family "constitution" with autonomy levels | MIT |
| [Nori Family Hub](https://letsdatascience.com/news/domus-next-unveils-nori-family-hub-ai-manager-5176ab2d) | Commercial product (photo-frame screen) | Merged Outlook, Apple and Google calendars; assigned, playful chores; meals respecting constraints; party plans; family memory (allergies, routines) | Commercial, in preview |
| [Home Mind](https://community.home-assistant.io/t/home-mind-conversation-agent-with-persistent-semantic-memory/984251) | Memory for Home Assistant | Facts extracted automatically after each conversation; a new fact replaces the old one; unused facts fade | AGPL-3.0 |
| [OpenVoiceOS](https://www.promptquorum.com/power-local-llm/openvoiceos-review) | Mycroft successor | Skill ecosystem, HiveMind satellites, LLM fallback; online speech recognition by default | Apache 2.0 |

**Practical lessons**

- **Latency**: users find local assistants slower than an Echo ([openHAB forum](https://community.openhab.org/t/revisiting-local-llm-powered-voice-assistants-in-2026/168251)). The fast path (F22), streamed voice (F23) and GPU-accelerated transcription are the answer.
- **Satellites**: small ESP32 boards struggle to run the wake word and music at the same time, and microphone and speaker placement matters a lot. This supports the choice of a Raspberry Pi with a real mic array.
- **Licenses**: several "Jarvis" projects are not open source (personal use only, or source-available). We take inspiration without reusing their code. Home Assistant, HomeClaw and Home OS have permissive licenses.

## 12. Product components and remote access

The product has four components. The server holds all the intelligence; the box, the mobile app and the website are only entry points to it.

| Component | Role | Content | Order |
| --- | --- | --- | --- |
| Server | The heart of Jarvis | Models (transcription, LLM, voice), memory, profiles and permissions, tools and plugins, proactivity engine, action log | 1 — prototype and V1 on the RTX 5090 laptop (M0–M6), dedicated machine in M10 |
| Telegram messaging | Interim app | Text and voice messages from outside, reminders, parental approval requests | 2 — M3 (approvals), M6 (full) |
| Box | Ears, voice and face in the living room | Microphones, speaker, camera, screen; deliberately simple, all computation on the server | 3 — Raspberry Pi satellite in M6; designed box with face and camera in M9 |
| Mobile app | Jarvis in your pocket | Messages and live voice calls, approval of sensitive actions, configuration (profiles, voice enrolment, connected accounts) | 4 — M8, replaces Telegram |
| Website | Product showcase | Presentation, then pre-orders and documentation | 5 — M12, once the product takes shape |

**Reaching Jarvis away from home**

- **Telegram first.** The bot API is free, accepts text and voice notes, and the server fetches the messages itself: no port to open on the home router. Each Telegram account is linked to a family profile, with the same permissions as at home.
- **WhatsApp optional only.** The official API is paid and business-oriented, and unofficial solutions risk getting the account banned.
- **Then the in-house app.** The phone joins the home network through an encrypted private network (Tailscale or WireGuard), exposing nothing on the internet. Voice calls use WebRTC and go through the same pipeline as in the living room: transcription, model, voice.
- **Parental approvals** arrive on the phone with real "Allow" and "Deny" buttons: Telegram buttons at first, app notifications later.
