// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

const texts = new Map(`Studio tools|Stüdyo araçları
Studio|Stüdyo
Tools|Araçlar
Gallery|Galeri
Jobs|İşler
jobs|iş
Create|Üretim
Libraries|Kütüphaneler
Manage|Yönetim
Projects & Scenes|Projeler ve Sahneler
Batch Generator|Toplu Üretim
Seed Matrix|Seed Matrisi
Before / After|Önce / Sonra
Prompt Library|Prompt Kütüphanesi
Asset Library|Medya Kütüphanesi
LoRA Browser|LoRA Tarayıcısı
Model Manager|Model Yöneticisi
Workflow Manager|İş Akışı Yöneticisi
Statistics|İstatistikler
VRAM & power|VRAM ve güç
Client Mode|Müşteri Modu
Client|Müşteri
Studio Mode|Stüdyo Modu
Video generation|Video üretimi
Image generation|Görsel üretimi
Video tools|Video araçları
Text to Video|Metinden Videoya
Image to Video|Görselden Videoya
Reference to Video|Referanstan Videoya
Motion Transfer|Hareket Aktarımı
Video Upscale|Video Büyütme
Compare Videos|Videoları Karşılaştır
Generate a video with sound from a written scene.|Sahneyi metinle tarif ederek sesli video oluştur.
Animate a source image with a prompt and optional reference audio.|Bir görseli prompt ve isteğe bağlı referans sesle canlandır.
Direct a video with reference images, clips and audio.|Referans görseller, klipler ve sesle video oluştur.
Transfer movement from a guide video to your reference subject.|Kaynak videodaki hareketi referans karaktere aktar.
Create images with the Z-Image Turbo workflow and your local LoRA.|Z-Image Turbo ve yerel LoRA dosyalarınla görsel oluştur.
Create images with optional prompt enhancement and LoRA styling.|Prompt geliştirme ve LoRA seçenekleriyle görsel oluştur.
Use the Solricks image workflow with its optional upscale pass.|Solricks iş akışıyla görsel üret ve isteğe bağlı olarak büyüt.
Upscale a source video while carrying its frame rate and audio.|Kaynak videonun kare hızını ve sesini koruyarak çözünürlüğü artır.
Combine two source clips into one comparison video.|İki klibi tek bir karşılaştırma videosunda birleştir.
Workflow inputs|İş akışı ayarları
Inputs|Girişler
Advanced|Gelişmiş
Output|Çıktı
Reset|Sıfırla
Presets|Ön ayarlar
Source media|Kaynak medya
Reference audio|Referans ses
Start image|Başlangıç görseli
Reference subject|Referans karakter
Second subject|İkinci karakter
Guide video|Hareket videosu
Source video|Kaynak video
Reference image 1|Referans görsel 1
Reference image 2|Referans görsel 2
Reference video 1|Referans video 1
Reference video 2|Referans video 2
Choose or drop a file|Dosya seç veya buraya bırak
Use workflow file|Kayıtlı dosyayı kullan
Assets|Medya
Batch|Toplu üretim
Remove|Kaldır
Delete|Sil
Invalid request URL.|Geçersiz istek adresi.
Request body is too large.|İstek boyutu sınırı aşıyor.
ComfyUI response timed out.|ComfyUI yanıt süresi doldu.
Confirm archive deletion.|Arşiv silme işlemini onayla.
Invalid archived output.|Geçersiz arşiv çıktısı.
Wait until the output is saved.|Çıktı kaydedilene kadar bekle.
Archived media not found.|Arşiv dosyası bulunamadı.
Could not delete archived output.|Arşiv çıktısı silinemedi.
Archived output deleted.|Arşiv çıktısı silindi.
Generation settings|Üretim ayarları
Comparison settings|Karşılaştırma ayarları
Aspect Ratio|En boy oranı
Aspect ratio|En boy oranı
Megapixels|Megapiksel
Duration (s)|Süre (sn)
Duration|Süre
Frame rate|Kare hızı
Diffusion model|Difüzyon modeli
Width|Genişlik
Height|Yükseklik
Exact base dimensions|Özel boyutlar
Randomize seed|Rastgele seed
Seed variations|Seed varyasyonları
Describe the shot or image|Sahneyi veya görseli tarif et
LoRA & style|LoRA ve stil
Manual Prompt (Auto OFF)|Manuel prompt (otomatik kapalı)
Auto Prompt Request|Otomatik prompt isteği
MiniMax H3 Upscaler|MiniMax H3 büyütme
RIFE VFI FPS Resample|RIFE VFI kare hızı dönüşümü
Minimax H3 Prompt Enhancer|MiniMax H3 prompt geliştirme
LLM thinking|LLM düşünme
LLM max tokens|LLM token sınırı
Steps|Adım sayısı
Sampler|Örnekleyici
Scheduler|Zamanlayıcı
Denoise|Gürültü giderme
Latent upscaler|Latent büyütücü
Refiner|İyileştirici
Output FPS|Çıktı FPS
Save draft|Taslağı kaydet
Load draft|Taslağı yükle
Draft saved.|Taslak kaydedildi.
Studio tools unavailable.|Stüdyo araçlarına erişilemiyor.
LoRA strength|LoRA ağırlığı
Strength 1|Ağırlık 1
Strength 2|Ağırlık 2
Enable LoRA|LoRA kullan
Enable LoRA 1|LoRA 1 kullan
Enable LoRA 2|LoRA 2 kullan
Enable Pika LoRA|Pika LoRA kullan
Pika strength|Pika ağırlığı
LoRA file|LoRA dosyası
LoRA trigger|LoRA tetikleyicisi
Custom Ref Audio|Özel referans ses
Text encoder|Metin kodlayıcı
Text encoder strength|Metin kodlayıcı ağırlığı
Audio VAE|Ses VAE
Stage 2 target megapixels|2. aşama hedef megapiksel
Target megapixels|Hedef megapiksel
Negative prompt|Negatif prompt
Enhance prompt|Promptu geliştir
Face Restore|Yüz iyileştirme
Advanced settings|Gelişmiş ayarlar
Output settings|Çıktı ayarları
Browse node parameters|Düğüm ayarlarına göz at
Node parameters|Düğüm ayarları
Changes here override the compiled node values for this workflow.|Buradaki ayarlar derlenen düğüm değerlerinin yerine geçer.
Reading workflow…|İş akışı okunuyor…
File name prefix|Dosya adı ön eki
Video format|Video biçimi
Pixel format|Piksel biçimi
Bitrate|Bit hızı
Bitrate in Mb/s|Bit hızı (Mb/sn)
Embed metadata|Üst verileri ekle
Save to ComfyUI output folder|ComfyUI çıktı klasörüne kaydet
Loop count|Döngü sayısı
Ping-pong loop|İleri geri oynat
Layout|Düzen
Fit videos to the same size|Videoları aynı boyuta getir
Upscale video|Videoyu büyüt
Compare videos|Videoları karşılaştır
Generate image|Görsel oluştur
Generate video|Video oluştur
Preparing workflow…|İş akışı hazırlanıyor…
Result preview|Sonuç önizlemesi
Output preview|Çıktı önizlemesi
No output yet|Henüz çıktı yok
Choose a smaller starting seed for this batch.|Bu seri için daha küçük bir başlangıç seed değeri seç.
The seed range is too small for this batch.|Seed aralığı bu seri için yetersiz.
The node does not provide a supported seed range.|Node desteklenen bir seed aralığı sunmuyor.
Your generated video will appear here.|Üretilen video burada görünecek.
Your generated image will appear here.|Üretilen görsel burada görünecek.
Choose two videos to preview sources or render a comparison.|Karşılaştırmak için iki video seç.
Waiting in queue|Sırada bekliyor
Waiting for ComfyUI|ComfyUI bekleniyor
Preparing workflow|İş akışı hazırlanıyor
Render failed|Üretim başarısız
The output will appear when the job finishes.|İş tamamlandığında çıktı burada görünecek.
ComfyUI returned an error. See workflow inputs for details.|ComfyUI hata verdi. İş akışı ayarlarını kontrol et.
ComfyUI finished without a previewable file.|ComfyUI önizlenebilir bir dosya üretmedi.
Saving to output…|Çıktı kaydediliyor…
ComfyUI connected|ComfyUI bağlı
ComfyUI offline|ComfyUI çevrimdışı
Connecting|Bağlanıyor
Temp|Sıcaklık
ComfyUI console|ComfyUI konsolu
Waiting for ComfyUI connection…|ComfyUI bağlantısı bekleniyor…
Waiting for ComfyUI logs…|ComfyUI kayıtları bekleniyor…
Start ComfyUI at|ComfyUI adresi
to load your installed models and render locally.|üzerinden bağlantı kurup yerel üretimi başlat.
Start local ComfyUI before running this workflow.|Önce yerel ComfyUI’yi başlat.
Live preview|Canlı önizleme
Rendering on your GPU|GPU üzerinde üretiliyor
Step|Adım
Waiting for progress|İlerleme bekleniyor
Elapsed|Geçen
Stage ETA|Aşama için kalan
Output Gallery|Çıktı Galerisi
Browse locally archived images and videos.|Yerel arşivdeki görselleri ve videoları incele.
Search outputs|Çıktılarda ara
All models|Tüm modeller
All dates|Tüm tarihler
All media|Tüm medya
Images|Görseller
Videos|Videolar
Image|Görsel
Audio|Ses
Favorites only|Yalnızca favoriler
Present favorites|Favorileri sun
No outputs match these filters.|Filtrelerle eşleşen çıktı yok.
Completed images and videos will appear here.|Tamamlanan görseller ve videolar burada görünecek.
Reuse settings|Ayarları yükle
Download|İndir
Show more|Daha fazla göster
Job Queue|İş Kuyruğu
Track Studio jobs across all workflows.|Tüm iş akışlarındaki üretimleri takip et.
Loading queue…|Kuyruk yükleniyor…
Studio jobs will appear here after submission.|Gönderilen işler burada görünecek.
Retry|Yeniden dene
Waiting|Bekliyor
Queued|Sırada
Running|Çalışıyor
Completed|Tamamlandı
Failed|Başarısız
Cancelled|İptal edildi
saved|Kaydedildi
running|Çalışıyor
queued|Sırada
waiting|Bekliyor
failed|Başarısız
empty|Çıktı yok
cancelled|İptal edildi
Save familiar settings for this workflow.|Bu akışın ayarlarını tekrar kullanmak için kaydet.
Preset name|Ön ayar adı
Save current settings|Ayarları kaydet
Load|Yükle
No presets for this workflow yet.|Bu akışın henüz ön ayarı yok.
Preset saved.|Ön ayar kaydedildi.
Preset loaded.|Ön ayar yüklendi.
Output settings loaded.|Çıktı ayarları yüklendi.
Access advanced tools and settings.|Gelişmiş araçlara ve ayarlara eriş.
Show prompt, media and generation controls. Hide technical panels.|Prompt, medya ve üretim ayarlarını göster. Teknik panelleri gizle.
Studio password|Stüdyo parolası
Studio password (optional)|Stüdyo parolası (isteğe bağlı)
Repeat password|Parolayı tekrarla
Setting a password starts new sessions in Client Mode.|Parola belirlendiğinde yeni oturumlar müşteri modunda açılır.
Open Studio|Stüdyoyu aç
Switch to Client Mode|Müşteri moduna geç
Incorrect password.|Parola hatalı.
Passwords do not match.|Parolalar eşleşmiyor.
Use at least 6 characters.|En az 6 karakter gir.
VRAM Cleanup|VRAM temizliği
Unload models and request memory cleanup while ComfyUI is idle.|ComfyUI boşta olduğunda modelleri bellekten kaldır.
Free VRAM|VRAM’i boşalt
Memory cleanup requested.|Bellek temizleme isteği gönderildi.
Auto Shutdown|Otomatik kapatma
Shut down this Windows PC once after all queued jobs have finished and outputs have been saved.|Tüm işler tamamlanıp çıktılar kaydedildiğinde bu Windows bilgisayarını bir kez kapat.
I have saved my work. Shut down after the queue.|Çalışmalarımı kaydettim. Kuyruk bitince bilgisayarı kapat.
Enable once|Bir kez etkinleştir
Cancel shutdown|Kapatmayı iptal et
Waiting for the queue|Kuyruk bekleniyor
Shutdown after queue|Kuyruk bitince kapat
Shutdown in|Kapatmaya kalan
Available on the local Windows host only.|Yerel Windows bilgisayarında kullanılabilir.
Off|Kapalı
Start a Studio job first.|Önce bir üretim başlat.
Wait until the queue is idle.|Kuyruğun boşalmasını bekle.
Add ComfyUI JSON files here or copy them into workflows.|ComfyUI JSON dosyalarını buraya ekle veya workflows klasörüne kopyala.
Drop JSON here or choose a file|JSON dosyasını buraya bırak veya seç
Rescan|Yeniden tara
Check node|Düğümü kontrol et
Missing model|Eksik model
Check dependencies|Bağımlılıkları kontrol et
No missing dependencies detected|Eksik bağımlılık saptanmadı
Connect ComfyUI to check dependencies.|Bağımlılık kontrolü için ComfyUI bağlantısı gerekli.
Select an output to enable this workflow.|Akışı etkinleştirmek için bir çıktı seç.
Workflow settings|İş akışı ayarları
Menu title|Menü adı
Category|Kategori
Icon|Simge
Output type|Çıktı tipi
Description|Açıklama
Settings|Ayarlar
Required|Zorunlu
Hidden|Gizli
Image upload|Görsel yükleme
Audio upload|Ses yükleme
Video upload|Video yükleme
Default|Varsayılan
Output nodes|Çıktı düğümleri
Input mapping|Giriş eşleştirme
Search fields|Alan ara
Enabled|Etkin
Save workflow|İş akışını kaydet
Imported workflow|İçe aktarılan iş akışı
Edit|Düzenle
Back|Geri
Cancel|İptal
Save|Kaydet
Send to|Şuraya gönder
Source ready|Kaynak hazır
Use last frame|Son kareyi kullan
Animate image|Görseli canlandır
Use as reference|Referans olarak kullan
Generate variation|Varyasyon oluştur
Queue with a new seed|Yeni seed ile sıraya al
Save to Asset Library|Medya kütüphanesine kaydet
Keep reusable characters, products, audio and references on this PC.|Karakter, ürün, ses ve referansları bu bilgisayarda sakla.
Add files|Dosya ekle
Media unavailable.|Medya kullanılamıyor.
Choose a supported image or video file.|Desteklenen bir görsel veya video seç.
Could not decode video. Try an MP4 or WebM clip.|Video açılamadı. MP4 veya WebM dosyası dene.
Could not decode image.|Görsel açılamadı.
Leave the prompt unchanged to keep Advanced prompt edits.|Gelişmiş prompt düzenlemelerini korumak için promptu değiştirme.
Could not resolve the batch prompt. Check Advanced node edits.|Toplu üretim promptu eşleştirilemedi. Gelişmiş node düzenlemelerini kontrol et.
Search assets|Medyada ara
All categories|Tüm kategoriler
No matching assets.|Eşleşen medya yok.
Use|Kullan
Before|Önce
After|Sonra
Select file|Dosya seç
Drag the divider to compare images or synchronized videos.|Görselleri veya eşzamanlı videoları karşılaştırmak için ayırıcıyı sürükle.
Choose two files.|İki dosya seç.
Play|Oynat
Pause|Duraklat
Prompt name|Prompt adı
Save prompt|Promptu kaydet
Search prompts|Promptlarda ara
No matching prompts.|Eşleşen prompt yok.
Append|Ekle
Remove this prompt?|Bu prompt kaldırılsın mı?
Prompt loaded.|Prompt yüklendi.
Choose a scene to group future jobs, media and settings.|Yeni işleri, medyayı ve ayarları gruplamak için bir sahne seç.
Project name|Proje adı
Project|Proje
New project|Yeni proje
Leave scene|Sahneden çık
Scene name|Sahne adı
Scene notes|Sahne notları
Add scene|Sahne ekle
Active|Etkin
Save & activate scene|Kaydet ve sahneyi etkinleştir
Production history|Üretim geçmişi
Create your first project.|İlk projeni oluştur.
Add your first scene.|İlk sahneni ekle.
No jobs in this scene yet.|Bu sahnede henüz üretim yok.
LoRA details|LoRA ayrıntıları
Trigger words|Tetikleyici kelimeler
Compatible models|Uyumlu modeller
Recommended strength|Önerilen ağırlık
Thumbnail|Küçük resim
Add to stack|Ek LoRA olarak kullan
Append trigger words|Tetikleyici kelimeleri ekle
Refresh|Yenile
Search LoRAs|LoRA ara
Compatibility unknown|Uyumluluk belirtilmemiş
No matching LoRAs.|Eşleşen LoRA yok.
LoRA added|LoRA eklendi
Search models|Model ara
Sizes refer to files found on disk.|Boyutlar diskte bulunan dosyalar için gösterilir.
Set STUDIO_MODELS_DIR to your ComfyUI models folder for file sizes.|Dosya boyutları için STUDIO_MODELS_DIR değerini ComfyUI models klasörüne ayarla.
files|dosya
Outputs|Çıktılar
Execution time|İşlem süresi
GPU busy (est.)|GPU süresi (tahmini)
Saved Studio jobs. GPU time is estimated from device utilization during sampling intervals. Missing measurements are excluded.|Kaydedilen işlerin GPU süresi, ölçüm aralıklarındaki kullanım oranından tahmin edilir. Eksik ölçümler toplamın dışındadır.
Date|Tarih
Prompts|Promptlar
Seeds|Seed değerleri
One prompt per line|Her satır ayrı bir prompt
Separate seeds with commas. Leave blank to use current seed settings.|Seed değerlerini virgülle ayır. Mevcut ayarları kullanmak için boş bırak.
Queue batch|Toplu sıraya al
Previous batches|Önceki üretimler
New matrix|Yeni matris
No batches yet. Create a new matrix to compare seeds.|Seed değerlerini karşılaştırmak için yeni bir matris oluştur.
Choose a workflow with a model loader.|Model yükleyicisi olan bir iş akışı seç.
Choose a workflow with a prompt or seed.|Prompt veya seed içeren bir iş akışı seç.
Choose between 1 and 64 jobs.|1 ile 64 arasında iş seç.
Enter whole, non-negative seeds.|Sıfır veya pozitif tam sayı gir.
jobs queued. See Jobs for each result.|iş sıraya alındı. Sonuçlara İşler bölümünden ulaşabilirsin.
Loading…|Yükleniyor…
Close panel|Paneli kapat
Show workflow menu|İş akışlarını göster
Open Gallery|Galeriyi aç
Open Job Queue|İş kuyruğunu aç
Could not save Studio settings.|Stüdyo ayarları kaydedilemedi.
Could not save Client Mode settings.|Müşteri modu ayarları kaydedilemedi.
Reconnect to ComfyUI|ComfyUI’ye yeniden bağlan`.split('\n').map(line => line.split('|')));

export function translateLabel(value, locale = 'en') {
  return locale === 'tr' && typeof value === 'string' ? texts.get(value) ?? value : value;
}

export function translateLegacy(value, locale = 'en') {
  if (locale !== 'tr' || typeof value !== 'string') return value;
  const exact = texts.get(value);
  if (exact) return exact;

  return value
    .replace(/^Source ready · (.+) \/ (.+)$/, (_, title, label) => 'Kaynak hazır · ' + translateLabel(title, locale) + ' / ' + translateLabel(label, locale))
    .replace(/^(LoRA added|Compatibility unknown|Check node|Missing model|Output nodes) · (.+)$/, (_, label, rest) => translateLabel(label, locale) + ' · ' + rest)
    .replace(/^(Check dependencies) \((\d+)\)$/, (_, label, count) => translateLabel(label, locale) + ' (' + count + ')')
    .replace(/^Enter a whole seed between (\d+) and (\d+)\.$/, (_, min, max) => min + ' ile ' + max + ' arasında bir tam sayı gir.')
    .replace(/^(saved|running|queued|waiting|failed|empty|cancelled) · (Seed .+)$/, (_, status, seed) => translateLabel(status, locale) + ' · ' + seed)
    .replace(/^Step (.+)$/, 'Adım $1')
    .replace(/^Elapsed (.+) · Stage ETA (.+)$/, 'Geçen $1 · Aşama için kalan $2')
    .replace(/^Shutdown in (.+)$/, 'Kapatmaya kalan $1')
    .replace(/^(\d+) jobs queued\. See Jobs for each result\.$/, '$1 iş sıraya alındı. Sonuçlara İşler bölümünden ulaşabilirsin.')
    .replace(/^(\d+) files · (.+)$/, '$1 dosya · $2')
    .replace(/^Production history · (.+)$/, 'Üretim geçmişi · $1')
    .replace(/^(.*) · pass (\d+)$/, (_, name, pass) => `${texts.get(name) || name} · ${pass}. aşama`)
    .replace(/^Queue (\d+) variations$/, '$1 varyasyonu sıraya al')
    .replace(/^Queue position (\d+)$/, 'Sıra $1')
    .replace(/^(\d+) outputs?$/, '$1 çıktı')
    .replace(/^(\d+) active · (\d+) total$/, '$1 etkin · toplam $2')
    .replace(/^(\d+) jobs$/, '$1 iş')
    .replace(/^Choose a file for (.+)\.$/, '$1 için dosya seç.')
    .replace(/^(.+) · Image$/, '$1 · Görsel');
}

const messages = {
  deleteArchive: [
    name => `Delete "${name}" from the Studio archive? This cannot be undone. The original ComfyUI file will be kept.`,
    name => `"${name}" Studio arşivinden silinsin mi? Bu işlem geri alınamaz. Orijinal ComfyUI dosyası korunacak.`
  ],
  assetUploadFailures: [
    (uploaded, total, details) => `Uploaded ${uploaded} of ${total} files. Failed: ${details}`,
    (uploaded, total, details) => `${total} dosyadan ${uploaded} tanesi yüklendi. Başarısız: ${details}`
  ],
  queuePosition: [(position) => `Queue position ${position}`, (position) => `Sıra ${position}`],
  currentNode: [(value, max) => `Current node: ${value} / ${max}`, (value, max) => `Geçerli düğüm: ${value} / ${max}`],
  sourceReady: [(title, label) => `Source ready · ${title} / ${label}`, (title, label) => `Kaynak hazır · ${translateLabel(title, 'tr')} / ${translateLabel(label, 'tr')}`],
  loraAdded: [(name) => `LoRA added · ${name}`, (name) => `LoRA eklendi · ${name}`],
  jobSeed: [(status, seed) => `${status} · Seed ${seed}`, (status, seed) => `${translateLabel(status, 'tr')} · Seed ${seed}`],
  jobPosition: [(status, pos) => `${status} · #${pos}`, (status, pos) => `${translateLabel(status, 'tr')} · #${pos}`],
  outputNodes: [(ids) => `Output nodes · ${ids}`, (ids) => `${translateLabel('Output nodes', 'tr')} · ${ids}`],
  missingNode: [(node) => `Check node · ${node}`, (node) => `${translateLabel('Check node', 'tr')} · ${node}`],
  missingModel: [(model) => `Missing model · ${model}`, (model) => `${translateLabel('Missing model', 'tr')} · ${model}`],
  legacy: [(value) => String(value), (value) => translateLegacy(String(value), 'tr')],
  jobs: [(count) => `${count} jobs`, (count) => `${count} iş`],
  outputs: [(count) => `${count} output${count === 1 ? '' : 's'}`, (count) => `${count} çıktı`],
  activeJobs: [(active, total) => `${active} active · ${total} total`, (active, total) => `${active} etkin · toplam ${total}`],
  offlineJobs: [(total) => `ComfyUI offline · ${total} local jobs`, (total) => `ComfyUI çevrimdışı · ${total} yerel iş`],
  files: [(count, size) => `${count} files · ${size}`, (count, size) => `${count} dosya · ${size}`],
  step: [(step, total) => `Step ${step} / ${total}`, (step, total) => `Adım ${step} / ${total}`],
  timing: [(elapsed, eta) => `Elapsed ${elapsed} · Stage ETA ${eta}`, (elapsed, eta) => `Geçen ${elapsed} · Aşama için kalan ${eta}`],
  shutdown: [(seconds) => `Shutdown in ${seconds} s`, (seconds) => `Kapatmaya kalan ${seconds} s`],
  history: [(count) => `Production history · ${count}`, (count) => `Üretim geçmişi · ${count}`],
  dependencies: [(count) => `Check dependencies (${count})`, (count) => `Bağımlılıkları kontrol et (${count})`],
  variations: [(count) => `Queue ${count} variations`, (count) => `${count} varyasyonu sıraya al`],
  batchQueued: [(count) => `${count} jobs queued. See Jobs for each result.`, (count) => `${count} iş sıraya alındı. Sonuçlara İşler bölümünden ulaşabilirsin.`]
};

export function formatMessage(key, args = [], locale = 'en') {
  const pair = Object.hasOwn(messages, key) ? messages[key] : null;
  return pair ? pair[locale === 'tr' ? 1 : 0](...args) : null;
}
