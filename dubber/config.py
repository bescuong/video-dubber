"""Language table, server-verified Microsoft Edge Neural Voice catalog, and default settings."""
from dataclasses import dataclass, asdict, field
from typing import List, Dict


@dataclass(frozen=True)
class VoiceOption:
    voice_id: str      # Verified Edge TTS neural voice ShortName
    name: str          # Display label in Vietnamese
    gender: str        # "male" | "female" | "child"
    region: str        # Country / accent tag
    pitch: str = "+0Hz"  # Optional prosody pitch adjustment for character variation
    rate_bias: int = 0   # Optional subtle rate offset (%)


@dataclass(frozen=True)
class Language:
    code: str          # whisper / ISO code (or locale like en-GB)
    whisper_code: str  # base whisper ISO-639-1 code
    name: str          # display name
    nllb: str          # NLLB-200 language code
    voice_male: str    # Primary default male Edge TTS voice
    voice_female: str  # Primary default female Edge TTS voice
    font: str          # Subtitle font able to render this script


# Priority & popular languages with distinct US vs UK English
LANGUAGES: Dict[str, Language] = {
    "vi": Language("vi", "vi", "🇻🇳 Tiếng Việt", "vie_Latn", "vi-VN-NamMinhNeural", "vi-VN-HoaiMyNeural", "Arial"),
    "en": Language("en", "en", "🇺🇸 Tiếng Anh - Mỹ (US)", "eng_Latn", "en-US-AndrewMultilingualNeural", "en-US-AvaMultilingualNeural", "Arial"),
    "en-GB": Language("en-GB", "en", "🇬🇧 Tiếng Anh - Anh (UK)", "eng_Latn", "en-GB-RyanNeural", "en-GB-SoniaNeural", "Arial"),
    "ko": Language("ko", "ko", "🇰🇷 Tiếng Hàn (Korean)", "kor_Hang", "ko-KR-InJoonNeural", "ko-KR-SunHiNeural", "Malgun Gothic"),
    "ja": Language("ja", "ja", "🇯🇵 Tiếng Nhật (Japanese)", "jpn_Jpan", "ja-JP-KeitaNeural", "ja-JP-NanamiNeural", "Yu Gothic"),
    "zh": Language("zh", "zh", "🇨🇳 Tiếng Trung (Chinese)", "zho_Hans", "zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural", "Microsoft YaHei"),
    "th": Language("th", "th", "🇹🇭 Tiếng Thái (Thai)", "tha_Thai", "th-TH-NiwatNeural", "th-TH-PremwadeeNeural", "Tahoma"),
    "id": Language("id", "id", "🇮🇩 Tiếng Indonesia", "ind_Latn", "id-ID-ArdiNeural", "id-ID-GadisNeural", "Arial"),
    "fr": Language("fr", "fr", "🇫🇷 Tiếng Pháp (French)", "fra_Latn", "fr-FR-HenriNeural", "fr-FR-DeniseNeural", "Arial"),
    "de": Language("de", "de", "🇩🇪 Tiếng Đức (German)", "deu_Latn", "de-DE-ChristophNeural", "de-DE-TanjaNeural", "Arial"),
    "es": Language("es", "es", "🇪🇸 Tiếng Tây Ban Nha", "spa_Latn", "es-ES-AlvaroNeural", "es-ES-ElviraNeural", "Arial"),
    "pt": Language("pt", "pt", "🇧🇷 Tiếng Bồ Đào Nha", "por_Latn", "pt-BR-AntonioNeural", "pt-BR-FranciscaNeural", "Arial"),
    "it": Language("it", "it", "🇮🇹 Tiếng Ý (Italian)", "ita_Latn", "it-IT-DiegoNeural", "it-IT-ElsaNeural", "Arial"),
    "ru": Language("ru", "ru", "🇷🇺 Tiếng Nga (Russian)", "rus_Cyrl", "ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural", "Arial"),
    "hi": Language("hi", "hi", "🇮🇳 Tiếng Ấn Độ (Hindi)", "hin_Deva", "hi-IN-MadhurNeural", "hi-IN-SwaraNeural", "Nirmala UI"),
}


# 100% Live Server-Verified Neural Voices per language (multi-character ready)
VOICE_CATALOG: Dict[str, List[VoiceOption]] = {
    "vi": [
        VoiceOption("vn:Thiện Minh", "🇻🇳 VieNeu v3.8 (48kHz): Thiện Minh — Nam Miền Bắc kể chuyện điện ảnh (Đề xuất)", "male", "Việt Nam"),
        VoiceOption("vn:Thái Sơn", "🇻🇳 VieNeu v3.8 (48kHz): Thái Sơn — Nam Miền Nam kể chuyện cuốn hút (Đề xuất)", "male", "Việt Nam"),
        VoiceOption("vn:Ngọc Linh", "🇻🇳 VieNeu v3.8 (48kHz): Ngọc Linh — Nữ Miền Bắc truyền cảm, sâu lắng (Đề xuất)", "female", "Việt Nam"),
        VoiceOption("vn:Thục Đoan", "🇻🇳 VieNeu v3.8 (48kHz): Thục Đoan — Nữ Miền Nam mềm mại, tự nhiên (Đề xuất)", "female", "Việt Nam"),
        VoiceOption("vn:Thanh Bình", "🇻🇳 VieNeu v3.8 (48kHz): Thanh Bình — Nam Miền Bắc trầm đĩnh đạc", "male", "Việt Nam"),
        VoiceOption("vn:Đức Trí", "🇻🇳 VieNeu v3.8 (48kHz): Đức Trí — Nam Miền Nam phân tích sâu sắc", "male", "Việt Nam"),
        VoiceOption("vn:Quang Sơn", "🇻🇳 VieNeu v3.8 (48kHz): Quang Sơn — Nam Miền Trung mộc mạc truyền cảm", "male", "Việt Nam"),
        VoiceOption("vn:Ngọc Trân", "🇻🇳 VieNeu v3.8 (48kHz): Ngọc Trân — Nữ Miền Trung dịu dàng cảm xúc", "female", "Việt Nam"),
        VoiceOption("vi-VN-HoaiMyNeural", "Hoài My — Nữ trẻ chuẩn, tự nhiên & truyền cảm (Edge Neural)", "female", "Việt Nam", "+0Hz"),
        VoiceOption("vi-VN-NamMinhNeural", "Nam Minh — Nam trẻ chuẩn, ấm áp & rõ ràng (Edge Neural)", "male", "Việt Nam", "+0Hz"),
        VoiceOption("vi-VN-NamMinhNeural", "Chú Hùng — Nam trung niên trầm ấm, thuyết minh", "male", "Việt Nam", "-8Hz"),
        VoiceOption("vi-VN-HoaiMyNeural", "Cô Lan — Nữ trung niên đằm thắm, chín chắn", "female", "Việt Nam", "-7Hz"),
        VoiceOption("vi-VN-NamMinhNeural", "Ông An — Ông lão điềm đạm, trầm ấm (Người già)", "male", "Việt Nam", "-15Hz"),
        VoiceOption("vi-VN-HoaiMyNeural", "Bà Hiền — Bà lão hiền hậu, ấm áp (Người già)", "female", "Việt Nam", "-13Hz"),
        VoiceOption("vi-VN-HoaiMyNeural", "Bé Mai — Giọng Trẻ em trong trẻo, lanh lợi", "child", "Việt Nam", "+20Hz"),
        VoiceOption("vi-VN-NamMinhNeural", "Minh Khôi — Nam thanh niên năng động (Vai phụ)", "male", "Việt Nam", "+6Hz"),
        VoiceOption("vi-VN-HoaiMyNeural", "Thảo Vy — Nữ trẻ trung, hoạt bát (Vai phụ)", "female", "Việt Nam", "+7Hz"),
    ],
    "en": [
        VoiceOption("en-US-AndrewMultilingualNeural", "Andrew HD — Nam Mỹ tự nhiên nhất, ấm áp (Đề xuất)", "male", "Mỹ (US)"),
        VoiceOption("en-US-AvaMultilingualNeural", "Ava HD — Nữ Mỹ hiện đại, truyền cảm (Đề xuất)", "female", "Mỹ (US)"),
        VoiceOption("en-US-BrianMultilingualNeural", "Brian HD — Nam Mỹ trẻ trung, review/vlog", "male", "Mỹ (US)"),
        VoiceOption("en-US-EmmaMultilingualNeural", "Emma HD — Nữ Mỹ dịu dàng, kể chuyện", "female", "Mỹ (US)"),
        VoiceOption("en-US-ChristopherNeural", "Christopher — Nam Mỹ trầm, thuyết minh phim", "male", "Mỹ (US)"),
        VoiceOption("en-US-RogerNeural", "Roger — Nam Mỹ chững chạc, lịch lãm", "male", "Mỹ (US)"),
        VoiceOption("en-US-EricNeural", "Eric — Nam Mỹ điềm đạm, sắc nét", "male", "Mỹ (US)"),
        VoiceOption("en-US-SteffanNeural", "Steffan — Nam Mỹ tin tức, thuyết trình", "male", "Mỹ (US)"),
        VoiceOption("en-US-GuyNeural", "Guy — Nam Mỹ phát thanh viên chuẩn", "male", "Mỹ (US)"),
        VoiceOption("en-US-AriaNeural", "Aria — Nữ Mỹ giàu cảm xúc, lồng tiếng phim", "female", "Mỹ (US)"),
        VoiceOption("en-US-JennyNeural", "Jenny — Nữ Mỹ thân thiện, tự nhiên", "female", "Mỹ (US)"),
        VoiceOption("en-US-MichelleNeural", "Michelle — Nữ Mỹ thanh lịch, nhẹ nhàng", "female", "Mỹ (US)"),
        VoiceOption("en-US-AnaNeural", "Ana — Giọng bé gái Mỹ (Thiếu nhi)", "child", "Mỹ (US)"),
    ],
    "en-GB": [
        VoiceOption("en-GB-RyanNeural", "Ryan — Nam Anh Quốc lịch lãm, chuẩn Hoàng gia (Đề xuất)", "male", "Anh (UK)"),
        VoiceOption("en-GB-SoniaNeural", "Sonia — Nữ Anh Quốc chuẩn BBC, sang trọng (Đề xuất)", "female", "Anh (UK)"),
        VoiceOption("en-GB-ThomasNeural", "Thomas — Nam Anh trầm ấm, kể chuyện/tài liệu", "male", "Anh (UK)"),
        VoiceOption("en-GB-LibbyNeural", "Libby — Nữ Anh trẻ trung, tự nhiên", "female", "Anh (UK)"),
        VoiceOption("en-AU-WilliamMultilingualNeural", "William HD — Nam Anh-Úc hiện đại, tự nhiên", "male", "Anh-Úc"),
        VoiceOption("en-GB-MaisieNeural", "Maisie — Giọng bé gái Anh Quốc (Thiếu nhi)", "child", "Anh (UK)"),
    ],
    "ko": [
        VoiceOption("st2:M1", "🇰🇷 Supertone M1 — Nam Hàn trầm ấm điện ảnh #1 영화 리뷰 (Supertonic ONNX)", "male", "Hàn Quốc"),
        VoiceOption("st2:F1", "🇰🇷 Supertone F1 — Nữ Hàn chuẩn Seoul, sắc nét & tự nhiên (Supertonic ONNX)", "female", "Hàn Quốc"),
        VoiceOption("st2:M3", "🇰🇷 Supertone M3 — Nam Hàn chững chạc, phân tích & phê bình (Supertonic ONNX)", "male", "Hàn Quốc"),
        VoiceOption("st2:F2", "🇰🇷 Supertone F2 — Nữ Hàn dịu dàng, kể chuyện cảm xúc (Supertonic ONNX)", "female", "Hàn Quốc"),
        VoiceOption("st2:M2", "🇰🇷 Supertone M2 — Nam Hàn trẻ năng động, Shorts / Hành động (Supertonic ONNX)", "male", "Hàn Quốc"),
        VoiceOption("st2:M5", "🇰🇷 Supertone M5 — Nam Hàn dày trầm, giật gân / lịch sử (Supertonic ONNX)", "male", "Hàn Quốc"),
        VoiceOption("ko-KR-SunHiNeural", "Sun-Hi (선희) — Nữ Hàn chuẩn, trong trẻo (Edge Neural)", "female", "Hàn Quốc"),
        VoiceOption("ko-KR-InJoonNeural", "In-Joon (인준) — Nam Hàn ấm áp, tự nhiên (Edge Neural)", "male", "Hàn Quốc"),
        VoiceOption("ko-KR-HyunsuMultilingualNeural", "Hyun-Su HD (현수) — Nam Hàn hiện đại, truyền cảm cao", "male", "Hàn Quốc"),
        VoiceOption("en-US-AvaMultilingualNeural", "Ji-woo HD — Nữ Hàn trẻ trung, tự nhiên đa cảm xúc", "female", "Hàn Quốc"),
        VoiceOption("en-US-EmmaMultilingualNeural", "Soo-jin HD — Nữ Hàn dịu dàng, kể chuyện phim", "female", "Hàn Quốc"),
        VoiceOption("ko-KR-InJoonNeural", "In-Joon (Trầm) — Nam Hàn trầm ổn, điện ảnh", "male", "Hàn Quốc", "-6Hz"),
        VoiceOption("ko-KR-SunHiNeural", "Seo-yeon — Giọng thiếu nữ / Trẻ em Hàn Quốc", "child", "Hàn Quốc", "+13Hz"),
    ],
    "ja": [
        VoiceOption("vv:13", "🇯🇵 VOICEVOX: 青山龍星 (Aoyama Ryusei) — Nam trầm điện ảnh #1 Review Nhật", "male", "Nhật Bản"),
        VoiceOption("vv:84", "🇯🇵 VOICEVOX: 青山龍星 (しっとり) — Nam trầm sâu lắng, giải mã phim", "male", "Nhật Bản"),
        VoiceOption("vv:21", "🇯🇵 VOICEVOX: 剣崎雌雄 (Kenzaki) — Nam trưởng thành, đĩnh đạc", "male", "Nhật Bản"),
        VoiceOption("vv:30", "🇯🇵 VOICEVOX: No.7 (アナウンス) — Nữ phát thanh viên truyền hình Nhật", "female", "Nhật Bản"),
        VoiceOption("vv:2", "🇯🇵 VOICEVOX: 四国めたん (Metan) — Nữ bình luận sắc sảo, rõ âm", "female", "Nhật Bản"),
        VoiceOption("vv:14", "🇯🇵 VOICEVOX: 冥鳴ひまり (Himari) — Nữ trầm dịu, tâm lý sâu sắc", "female", "Nhật Bản"),
        VoiceOption("vv:8", "🇯🇵 VOICEVOX: 春日部つむぎ (Tsumugi) — Nữ trẻ tự nhiên, gần gũi", "female", "Nhật Bản"),
        VoiceOption("vv:3", "🇯🇵 VOICEVOX: ずんだもん (Zundamon) — Giọng quốc dân Shorts / Giải thích Nhật", "child", "Nhật Bản"),
        VoiceOption("ja-JP-NanamiNeural", "Nanami (七海) — Nữ Nhật chuẩn, trong sáng (Edge Neural)", "female", "Nhật Bản"),
        VoiceOption("ja-JP-KeitaNeural", "Keita (圭太) — Nam Nhật trẻ trung, rõ ràng (Edge Neural)", "male", "Nhật Bản"),
        VoiceOption("en-US-AndrewMultilingualNeural", "Kenji HD — Nam Nhật trầm ấm, tự nhiên", "male", "Nhật Bản"),
        VoiceOption("en-US-AvaMultilingualNeural", "Yuki HD — Nữ Nhật hiện đại, truyền cảm", "female", "Nhật Bản"),
        VoiceOption("en-US-BrianMultilingualNeural", "Haruto HD — Nam Nhật năng động, đời thường", "male", "Nhật Bản"),
        VoiceOption("en-US-EmmaMultilingualNeural", "Mio HD — Nữ Nhật dịu dàng, nhẹ nhàng", "female", "Nhật Bản"),
        VoiceOption("ja-JP-KeitaNeural", "Daiki (Trầm) — Nam Nhật trầm hùng, thuyết minh", "male", "Nhật Bản", "-6Hz"),
        VoiceOption("ja-JP-NanamiNeural", "Hina — Giọng thiếu nữ / Anime Nhật Bản", "child", "Nhật Bản", "+13Hz"),
    ],
    "zh": [
        VoiceOption("zh-CN-XiaoxiaoNeural", "Xiaoxiao (晓晓) — Nữ Trung tự nhiên, đa cảm xúc (Đề xuất)", "female", "Trung Quốc"),
        VoiceOption("zh-CN-YunxiNeural", "Yunxi (云希) — Nam Trung trẻ, review phim cực chuẩn (Đề xuất)", "male", "Trung Quốc"),
        VoiceOption("zh-CN-YunjianNeural", "Yunjian (云健) — Nam Trung trầm hùng, phim hành động", "male", "Trung Quốc"),
        VoiceOption("zh-CN-YunyangNeural", "Yunyang (云扬) — Nam Trung chuẩn phát thanh viên", "male", "Trung Quốc"),
        VoiceOption("zh-CN-XiaoyiNeural", "Xiaoyi (晓伊) — Nữ Trung hoạt bát, ngọt ngào", "female", "Trung Quốc"),
        VoiceOption("zh-TW-HsiaoChenNeural", "HsiaoChen (曉臻) — Nữ Đài Loan dịu dàng", "female", "Đài Loan"),
        VoiceOption("zh-TW-YunJheNeural", "YunJhe (雲哲) — Nam Đài Loan ấm áp", "male", "Đài Loan"),
        VoiceOption("zh-CN-YunxiaNeural", "Yunxia (云夏) — Giọng thiếu niên / Trẻ em", "child", "Trung Quốc"),
    ],
    "th": [
        VoiceOption("th-TH-PremwadeeNeural", "Premwadee — Nữ Thái chuẩn, tự nhiên", "female", "Thái Lan"),
        VoiceOption("th-TH-NiwatNeural", "Niwat — Nam Thái chuẩn, rõ ràng", "male", "Thái Lan"),
    ],
    "id": [
        VoiceOption("id-ID-GadisNeural", "Gadis — Nữ Indonesia chuẩn", "female", "Indonesia"),
        VoiceOption("id-ID-ArdiNeural", "Ardi — Nam Indonesia chuẩn", "male", "Indonesia"),
    ],
    "fr": [
        VoiceOption("fr-FR-VivienneMultilingualNeural", "Vivienne HD — Nữ Pháp hiện đại, tự nhiên", "female", "Pháp"),
        VoiceOption("fr-FR-RemyMultilingualNeural", "Rémy HD — Nam Pháp ấm áp, lịch lãm", "male", "Pháp"),
        VoiceOption("fr-FR-DeniseNeural", "Denise — Nữ Pháp thanh lịch chuẩn", "female", "Pháp"),
        VoiceOption("fr-FR-HenriNeural", "Henri — Nam Pháp cổ điển", "male", "Pháp"),
        VoiceOption("fr-FR-EloiseNeural", "Eloise — Giọng thiếu nhi Pháp", "child", "Pháp"),
    ],
    "de": [
        VoiceOption("de-DE-TanjaNeural", "Tanja — Nữ Đức chuẩn, tự nhiên", "female", "Đức"),
        VoiceOption("de-DE-ChristophNeural", "Christoph — Nam Đức trầm ấm", "male", "Đức"),
    ],
    "es": [
        VoiceOption("es-ES-ElviraNeural", "Elvira — Nữ Tây Ban Nha chuẩn", "female", "Tây Ban Nha"),
        VoiceOption("es-ES-AlvaroNeural", "Alvaro — Nam Tây Ban Nha trầm ấm", "male", "Tây Ban Nha"),
        VoiceOption("es-ES-XimenaNeural", "Ximena — Nữ Tây Ban Nha trẻ trung", "female", "Tây Ban Nha"),
        VoiceOption("es-MX-DaliaNeural", "Dalia — Nữ Mexico / Mỹ Latin tự nhiên", "female", "Mexico"),
        VoiceOption("es-MX-JorgeNeural", "Jorge — Nam Mexico / Mỹ Latin", "male", "Mexico"),
    ],
    "pt": [
        VoiceOption("pt-BR-ThalitaMultilingualNeural", "Thalita HD — Nữ Brazil truyền cảm", "female", "Brazil"),
        VoiceOption("pt-BR-FranciscaNeural", "Francisca — Nữ Bồ Đào Nha (Brazil) tự nhiên", "female", "Brazil"),
        VoiceOption("pt-BR-AntonioNeural", "Antonio — Nam Bồ Đào Nha (Brazil) chuẩn", "male", "Brazil"),
    ],
    "it": [
        VoiceOption("it-IT-GiuseppeMultilingualNeural", "Giuseppe HD — Nam Ý tự nhiên, truyền cảm", "male", "Ý"),
        VoiceOption("it-IT-ElsaNeural", "Elsa — Nữ Ý trong sáng", "female", "Ý"),
        VoiceOption("it-IT-IsabellaNeural", "Isabella — Nữ Ý thanh lịch", "female", "Ý"),
        VoiceOption("it-IT-DiegoNeural", "Diego — Nam Ý trầm ấm", "male", "Ý"),
    ],
    "ru": [
        VoiceOption("ru-RU-SvetlanaNeural", "Svetlana — Nữ Nga chuẩn, trong sáng", "female", "Nga"),
        VoiceOption("ru-RU-DmitryNeural", "Dmitry — Nam Nga trầm hùng", "male", "Nga"),
    ],
    "hi": [
        VoiceOption("hi-IN-SwaraNeural", "Swara — Nữ Ấn Độ tự nhiên", "female", "Ấn Độ"),
        VoiceOption("hi-IN-MadhurNeural", "Madhur — Nam Ấn Độ chuẩn", "male", "Ấn Độ"),
    ],
}


SAMPLE_PREVIEW_TEXT: Dict[str, str] = {
    "vi": (
        "Các em cứ thử luộc đúng một con gà lên. Không cần chặt, các em để nó nguội xong các em ngồi xé, "
        "hai vợ chồng xé, cả những đứa con nhỏ các cháu nó không ăn được thì các em xé nhỏ đút cho các cháu ăn. "
        "Xong hai vợ chồng em ăn bằng một con gà luộc lên không chặt ra, mà chỉ xé trên mâm, "
        "các em ăn cảm thấy ngon và thú vị như thế nào."
    ),
    "en": (
        "Just try boiling one whole chicken. Don't chop it up — let it cool down, then sit together and shred it by hand. "
        "You and your spouse tear it apart, and for the little kids who can't eat big pieces, shred it finely and feed them. "
        "Then the two of you eat that whole boiled chicken without chopping it, just tearing it right on the tray — "
        "see how delicious and fun it feels."
    ),
    "en-GB": (
        "Just try boiling one whole chicken. No need to chop it — leave it to cool, then sit down and shred it by hand. "
        "Both of you pull it apart, and for the little ones who can't manage big pieces, tear it up finely and feed them. "
        "Then the two of you eat that whole boiled chicken unchopped, simply shredded straight on the platter — "
        "just imagine how tasty and delightful it feels."
    ),
    "ko": (
        "닭 한 마리를 통째로 삶아 보세요. 자르지 말고 식힌 다음에 앉아서 부부가 같이 손으로 찢어 보세요. "
        "어린 아이들이 못 먹으면 잘게 찢어서 입에 넣어 주고요. "
        "그렇게 자르지 않은 통닭 한 마리를 쟁반 위에서 손으로 찢어 부부가 같이 먹어 보면 얼마나 맛있고 재미있는지 느껴 보세요."
    ),
    "ja": (
        "丸鶏を一羽そのまま茹でてみてください。切らずに冷ましてから、夫婦で座って手でほぐしてみましょう。"
        "小さなお子さんが食べにくければ、細かく裂いて食べさせてあげてください。"
        "切らずに大皿の上で手でほぐしながら夫婦で食べる茹で鶏が、どれほど美味しくて楽しいか味わってみてください。"
    ),
    "zh": (
        "你们就试着煮一整只鸡吧。不用切，放凉之后夫妻俩坐在一起手撕，家里的小孩子咬不动的话，就撕碎了喂给他们吃。"
        "就这样夫妻俩吃着一整只没切开的白斩鸡，直接在盘子里手撕着吃，感受一下那是多么美味又有趣啊。"
    ),
    "th": (
        "ลองต้มไก่ทั้งตัวดูสักตัวสิครับ ไม่ต้องสับนะ ปล่อยให้เย็นแล้วมานั่งฉีกกินกันสองสามีภรรยา "
        "ส่วนลูกเล็กๆ ที่ยังเคี้ยวไม่ได้ก็ฉีกเป็นชิ้นเล็กๆ ป้อนให้ลูกกิน "
        "แล้วสองสามีภรรยาก็กินไก่ต้มทั้งตัวแบบไม่ต้องสับ แค่ฉีกกินกันบนถาด ลองดูสิว่าจะอร่อยและสนุกแค่ไหน"
    ),
    "id": (
        "Coba saja rebus satu ekor ayam utuh. Tidak perlu dipotong, biarkan dingin lalu duduk berdua suami istri sambil menyuwirnya. "
        "Untuk anak-anak kecil yang belum bisa makan potongan besar, suwir kecil-kecil lalu suapi mereka. "
        "Lalu kalian berdua makan satu ekor ayam rebus utuh tanpa dipotong, hanya disuwir langsung di atas nampan, "
        "rasakan betapa nikmat dan serunya."
    ),
    "fr": (
        "Essayez donc de faire bouillir un poulet entier. Pas besoin de le découper : laissez-le refroidir, "
        "puis asseyez-vous tous les deux pour l'effilocher à la main. Pour les petits enfants qui ne peuvent pas manger de gros morceaux, "
        "effilochez-le finement pour les nourrir. Ensuite, dégustez à deux ce poulet entier sans le couper, "
        "simplement effiloché sur le plateau, et voyez comme c'est délicieux et convivial."
    ),
    "de": (
        "Probiert doch einfach mal aus, ein ganzes Hähnchen zu kochen. Nicht zerschneiden — lasst es abkühlen "
        "und zupft es dann gemeinsam als Ehepaar mit den Händen auseinander. Für die kleinen Kinder, die große Stücke nicht essen können, "
        "zupft ihr es fein und füttert sie. Und dann esst ihr zu zweit dieses ganze gekochte Hähnchen ungeschnitten, "
        "einfach direkt vom Tablett gezupft — spürt mal, wie lecker und schön das ist."
    ),
    "es": (
        "Prueben a hervir un pollo entero. No hace falta cortarlo: déjenlo enfriar y siéntense en pareja a desmenuzarlo con las manos. "
        "Si los niños pequeños no pueden comer trozos grandes, desmenúcenlo bien finito para darles de comer. "
        "Luego disfruten entre los dos de ese pollo entero sin cortar, solo desmenuzado sobre la bandeja, "
        "y sientan lo delicioso y divertido que es."
    ),
    "pt": (
        "Experimentem cozinhar um frango inteiro. Não precisa cortar: deixem esfriar e sentem-se juntos, marido e mulher, "
        "para desfiar com as mãos. Para as crianças pequenas que não conseguem comer pedaços grandes, "
        "desfiem bem fininho e deem na boca delas. Depois, comam juntos esse frango inteiro sem cortar, "
        "só desfiando direto na bandeja, e sintam como fica delicioso e divertido."
    ),
    "it": (
        "Provate a bollire un pollo intero. Non serve tagliarlo: lasciatelo raffreddare e poi sedetevi insieme, "
        "marito e moglie, a sfilacciarlo con le mani. Per i bambini piccoli che non riescono a mangiare i pezzi grandi, "
        "sfilacciatelo finemente e imboccateli. Poi gustate in due quel pollo bollito intero senza tagliarlo, "
        "semplicemente sfilacciato sul vassoio, e sentite quanto è buono e divertente."
    ),
    "ru": (
        "Попробуйте просто сварить целую курицу. Не нужно её резать — дайте ей остыть, а потом садитесь вдвоём и разбирайте руками. "
        "Если маленькие дети не могут жевать большие куски, нарвите помельче и покормите их. "
        "А потом поешьте вдвоём эту целую варёную курицу, не разрезая, а просто разбирая прямо на подносе — "
        "почувствуйте, как это вкусно и душевно."
    ),
    "hi": (
        "आप बस एक पूरा चिकन उबालकर देखिए। इसे काटने की ज़रूरत नहीं है, ठंडा होने के बाद पति-पत्नी साथ बैठकर हाथ से इसके रेशे तोड़िए। "
        "जो छोटे बच्चे बड़े टुकड़े नहीं खा सकते, उनके लिए बारीक तोड़कर उन्हें खिलाइए। "
        "फिर पति-पत्नी बिना काटे उस पूरे उबले चिकन को सीधे थाली में हाथ से तोड़कर खाइए, और महसूस कीजिए कि यह कितना स्वादिष्ट और मज़ेदार लगता है।"
    ),
}


def get_voices_for_lang(lang_code: str) -> List[VoiceOption]:
    if lang_code in VOICE_CATALOG:
        return VOICE_CATALOG[lang_code]
    lang = LANGUAGES.get(lang_code, LANGUAGES["vi"])
    return [
        VoiceOption(lang.voice_female, f"Giọng Nữ ({lang.name})", "female", lang.name),
        VoiceOption(lang.voice_male, f"Giọng Nam ({lang.name})", "male", lang.name),
    ]


def encode_voice_spec(opt: VoiceOption) -> str:
    """Encode voice_id and optional pitch offset into a compact string 'voice_id|pitch'."""
    if opt.pitch and opt.pitch != "+0Hz":
        return f"{opt.voice_id}|{opt.pitch}"
    return opt.voice_id


def decode_voice_spec(spec: str) -> tuple[str, str]:
    """Return (voice_id, pitch) from encoded spec."""
    if "|" in (spec or ""):
        vid, pitch = spec.split("|", 1)
        return vid.strip(), (pitch.strip() or "+0Hz")
    return (spec or "").strip(), "+0Hz"


WHISPER_MODELS = ["gemini-transcribe", "small", "medium", "large-v3-turbo", "large-v3", "base", "tiny"]
NLLB_MODELS = {
    "NLLB 600M (Nhanh, nhẹ VRAM)": "facebook/nllb-200-distilled-600M",
    "NLLB 1.3B (Dịch mượt & chuẩn hơn)": "facebook/nllb-200-distilled-1.3B",
}


@dataclass
class Settings:
    process_mode: str = "dub_audio"      # "dub_audio" | "ocr_sub_only" | "ocr_sub_dub"
    source_lang: str = "auto"            # "auto" or key of LANGUAGES
    target_lang: str = "vi"
    whisper_model: str = "medium"
    translation_engine: str = "gemini"   # "gemini" | "google_free" | "offline_llm" | "nllb"
    offline_llm_model: str = "qwen2.5-3b" # "qwen2.5-3b" | "qwen2.5-7b" | "ollama"
    translation_style: str = "auto_natural"  # key of gemini_translate.TRANSLATION_STYLES
    translation_notes: str = ""          # custom pronoun/glossary instructions
    gemini_fallback_nllb: bool = True    # fallback to NLLB only if all 8 Gemini models exhaust quota
    nllb_model: str = "facebook/nllb-200-distilled-600M"
    use_gpu: bool = True
    separate_vocals: bool = True         # Keep background music/effects
    audio_mix_mode: str = "clean_bgm"    # "clean_bgm" | "voiceover_duck" | "sep_blend" | "dub_only"
    separator_mode: str = "demucs"       # "demucs" (2-stem) | "bandit_keep_both" (3-stem Music+SFX) | "bandit_sfx_only" (3-stem SFX only, remove music!)
    original_vocals_volume: float = 0.22 # 0..1, relative level of original voice/track when kept underneath dubbing
    dub_volume: float = 1.10
    keep_orig_audio_track: bool = False  # Keep original audio as secondary audio stream (Track 2) in MP4
    speech_speed: float = 1.00           # User-adjustable base voice speed (0.70x slower .. 1.50x faster)
    voice_pitch_hz: int = 0              # User-adjustable voice pitch offset (-20Hz deeper .. +20Hz brighter)
    max_speedup: float = 1.28            # crisp anti-slur TTS speed ceiling (<=1.28x keeps every syllable clear)
    min_gap_ms: int = 240                # natural 240ms breath pause between consecutive sentences
    diarization_mode: str = "auto_multi" # "auto_multi" | "single_auto" | "force_male" | "force_female"
    tts_engine: str = "omnivoice"        # "omnivoice" | "vieneu_vi" | "edge" | "gemini_live" | "voicevox" | "supertonic_ko"
    vieneu_preset: str = "vn:auto_roles"     # key in vieneu_tts.VIENEU_PRESETS (or "vn:myvoice:<id>")
    gemini_voice_preset: str = "auto_roles"  # key in gemini_hub.GEMINI_VOICE_PRESETS
    voicevox_preset: str = "vv:auto_roles"   # key in native_jk_tts.VOICEVOX_PRESETS
    supertonic_ko_preset: str = "st2:auto_roles"  # key in native_jk_tts.SUPERTONIC_KO_PRESETS
    omnivoice_preset: str = "design_auto" # default native clear voice design, or "myvoice:<id>" from Voice Recorder!
    omnivoice_ref_audio: str = ""        # custom .wav/.mp3 path when omnivoice_preset == "clone_file"
    omnivoice_steps: int = 16            # OmniVoice diffusion steps: 16 (fast crisp) | 24 (high) | 32 (ultra)
    voice_mode: str = "auto_character"   # auto_character | auto | male | female | custom (Edge TTS)
    custom_voice: str = ""               # encoded voice spec when voice_mode == "custom" (Edge TTS)
    # subtitles
    blur_old_subs: bool = True
    burn_new_subs: bool = True
    sub_style_mode: str = "standard"     # "standard" | "karaoke" (word-by-word gold highlight) | "bilingual" (Translated + Source)
    save_external_srt: bool = False      # Save companion Title.<lang>.srt alongside rendered video
    sub_region_left: float = 0.02        # horizontal left edge of movable ROI (0..1)
    sub_region_right: float = 0.98       # horizontal right edge of movable ROI (0..1)
    sub_region_top: float = 0.72         # vertical top edge of movable ROI (0..1)
    sub_region_bottom: float = 0.98      # vertical bottom edge of movable ROI (0..1)
    ocr_fps: float = 4.0                 # frames per second sampled for OCR (4fps = 0.25s + Smart Frame-Skip)
    blur_style: str = "inpaint_blur"     # inpaint_blur | box | blur | pixelate
    sub_font_size: int = 0               # 0 = auto consistent size
    sub_place_on_old: bool = True        # align unified subtitle Y-band with old subs
    sub_bg_box: bool = False             # semi-transparent dark backdrop behind new subtitle text
    sub_extra_margin_v: int = 0          # extra bottom margin (px) to elevate subs above Copyright Shield banner
    # Logo & Watermark Removal (Static multi-box + Moving/Bouncing tracker + Delogo/Telea/AI LaMa Patch)
    remove_watermarks: bool = False
    wm_boxes: List[List[float]] = field(default_factory=list)  # normalized [x1, y1, x2, y2] static boxes
    wm_auto_static: bool = True          # auto-detect persistent corner logos if no manual box drawn
    wm_auto_moving: bool = False         # track moving/bouncing watermarks (TikTok/Douyin/Kuaishou)
    wm_method: str = "telea"             # "delogo" | "telea" | "lama_ai"
    # Re-up framing & post copy
    reup_enabled: bool = False           # Apply Re-up frame/PiP/logo in the same pass
    reup_aspect: str = "9:16"            # "original" | "9:16" | "1:1" | "4:5" | "16:9"
    reup_layout: str = "blur_pad"        # "blur_pad" | "crop_fill" | "pip"
    reup_logo_path: str = ""             # Optional PNG/JPG watermark logo
    reup_logo_pos: str = "top_right"     # "top_right" | "top_left" | "bottom_right" | "bottom_left"
    reup_logo_scale: int = 14            # Logo width % of canvas (5..40)
    reup_gen_post_txt: bool = False      # Auto-generate Title.post.txt (Title, Summary, Description & Hashtags)
    video_crf: int = 20

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)
