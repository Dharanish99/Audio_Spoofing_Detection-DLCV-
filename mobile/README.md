# Voice Check mobile app

An Expo / React Native companion to the laptop-hosted audio screening service. The mobile app contains no model: it selects a WAV/FLAC recording, sends it over the private Wi-Fi network to the laptop, and presents the existing API result. Audio is not saved by this app after analysis.

## Start on a phone

1. On the laptop, stop any existing backend terminal that is bound to `127.0.0.1:8000` with `Ctrl+C`.
2. From the project root, run `./run-mobile-backend.ps1`. The script prints the laptop's current Wi-Fi URL. Leave this terminal open.
3. In a second terminal, run:

   ```powershell
   cd mobile
   npm ci
   npm start -- --lan
   ```

4. Install **Expo Go** on the phone and scan the QR code shown by Expo. The phone and laptop must be on the same Wi-Fi network.
5. On first launch, the app defaults to `EXPO_PUBLIC_API_URL` (from `mobile/.env` if set, otherwise `http://192.168.1.20:8000`). Tap the connection row and save the laptop URL printed by `run-mobile-backend.ps1` (for example `http://192.168.1.50:8000`).
6. Select a WAV or FLAC recording and tap **Analyze recording**.

The existing web interface stays in `../frontend/` and remains available from the same backend at `http://<laptop-wifi-ip>:8000`.

## Network notes

- The mobile launcher binds the API to the active laptop LAN IPv4 address. The original `run.ps1` remains loopback-only.
- Use a trusted private Wi-Fi network. The app uses HTTP on the LAN; it does not expose a public tunnel or cloud service.
- If Expo Go cannot load the project or the phone cannot reach `/api/status`, check that the address is current, both devices are on the same non-guest Wi-Fi, and your firewall allows Node/Expo on TCP 8081 and Python/Uvicorn on TCP 8000 on a **Private** network profile (avoid creating inbound rules on public Wi-Fi).
- The API accepts WAV/FLAC up to 80 MB. The backend rejects larger, unsupported, or unreadable inputs.

## UX decisions and visual research

The app uses a deliberately compact one-screen flow: server status, one file-selection action, one analysis action, then the screening result. It avoids adding a recording feature or cloud account flow because the user asked to select audio and keep inference on the laptop. Connection settings are available in a bottom sheet so the LAN address can be corrected when DHCP changes it. Result copy repeats that the score is uncalibrated and only a screening aid.

The visual system takes inspiration from public Nothing references without reusing its logo, proprietary fonts, or product artwork:

- Monochrome layouts and small, intentional information groupings, based on [Nothing OS 2.0](https://whatsnew-phone1.nothing.tech/) and its [Nothing OS 5.0 design overview](https://np.nothing.tech/nothing-os).
- A functional dotted audio motif, informed by the [Glyph Interface](https://support.nothing.tech/hc/en-us/articles/43227904206097-What-is-the-Glyph-Interface), the [Glyph Matrix support guide](https://support.nothing.tech/hc/en-us/articles/36481325627793-How-do-I-turn-on-Glyph-matrix), and the [community music visualizer](https://playground.nothing.tech/detail/toy/Kmd3M9HHcA2Ve5ii).
- Clean, restrained product surfaces and visible technical cues, informed by Nothing's [transparent design-language statement](https://in.nothing.tech/about) and [Phone (4a) Pro product page](https://in.nothing.tech/products/phone-4a-pro).
- The current software design lead/community posts were reviewed for dot-matrix typography, customisable lock screens, and the role of widgets: [Nothing OS 3.0 design AMA](https://nothing.community/d/17007-ama-nothing-os-30-with-yuri-software-design-lead) and [Nothing OS evolution](https://nothing.community/d/61774/6).

## Stack

- Expo SDK 58, React Native 0.88, TypeScript.
- Expo Document Picker for native file selection; AsyncStorage stores only the laptop API address.
- React Native's native `XMLHttpRequest` sends the picker URI as multipart form data to the existing FastAPI `/api/analyze` endpoint. This bypasses Expo SDK 58's custom `fetch` serializer, which does not accept React Native URI-backed file parts.
- Android cleartext HTTP is enabled for local development because the laptop API uses private-network HTTP. Keep the configured endpoint on a trusted LAN.
