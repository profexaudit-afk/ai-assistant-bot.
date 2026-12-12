/**
 * PROFEX — приём заявок от Telegram-бота в таблицу «Заявки PROFEX».
 * Вставить в: таблица → Расширения → Apps Script. Заменить SECRET на свой код.
 * Развернуть: Начать развертывание → Новое развертывание → Веб-приложение,
 * «Запуск от имени»: Я, «Доступ»: Все. Скопировать URL веб-приложения.
 */
const SECRET = 'ЗАМЕНИТЕ_НА_СВОЙ_КОД';
const SHEET_NAME = 'Заявки';

function doPost(e) {
  try {
    const d = JSON.parse(e.postData.contents);
    if (d.secret !== SECRET) return out_({ ok: false, error: 'forbidden' });
    const sh = SpreadsheetApp.getActive().getSheetByName(SHEET_NAME);
    const clean = (v) => String(v || '').replace(/^[=+\-@]/, "'$&").slice(0, 1000);
    const tz = Session.getScriptTimeZone();
    const today = new Date(Utilities.formatDate(new Date(), 'Asia/Tashkent', 'yyyy/MM/dd'));
    const row = [
      today,
      clean(d.name),
      clean(d.company),
      "'" + String(d.contact || '').slice(0, 200),
      clean(d.language),
      clean(d.source || 'Telegram'),
      clean(d.service),
      clean(d.status || 'Новая'),
      '',
      '',
      '',
      clean(d.comment),
    ];
    const lock = LockService.getScriptLock();
    lock.waitLock(20000);
    try {
      const last = Math.max(sh.getLastRow(), 1);
      sh.getRange(last + 1, 1, 1, row.length).setValues([row]);
    } finally {
      lock.releaseLock();
    }
    return out_({ ok: true });
  } catch (err) {
    return out_({ ok: false, error: String(err) });
  }
}

function out_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
