## Подход к решению
## Данные

Использован открытый датасет LogoDet-3K (Apple subset)

Дополнительно собраны изображения из интернета

Выполнена ручная разметка  примеров

Добавлены негативные изображения без логотипа

## Модель

YOLOv8 (Ultralytics)

Дообучение на кастомном датасете

Итеративное улучшение recall за счёт hard positives

Валидация

Отдельный тестовый набор

IoU threshold = 0.5

Метрика: Precision / Recall / F1-score

Финальная модель:

Precision: 1.0000
Recall:    0.6024
F1-score:  0.7519

API

FastAPI

## Запуск через Docker

``` docker build -t apple-logo-api .```

``` docker run -p 8000:8000 apple-logo-api ```
## Детекция логотипа
``` POST http://localhost:8000/detect \ -F "file=@data/apple/images/test/apple_000015.jpg" ```
## Изображение без логотипа
```  curl -X POST http://localhost:8000/detect \ -F "file=@data/apple/images/test/neg_apple_000001.jpg" ```