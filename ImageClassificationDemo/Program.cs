using ImageClassifier.Core;
using Microsoft.ML;
using Microsoft.ML.Vision;

string baseDir = AppContext.BaseDirectory;
string trainRoot = Path.Combine(baseDir, "assets", "train");
string modelOutputPath = Path.Combine(baseDir, "imageClassifier.zip");

if (!Directory.Exists(trainRoot))
{
    Console.WriteLine($"Папка с обучающими данными не найдена: {trainRoot}");
    Console.WriteLine("Создайте assets/train/{food,toy,appliance} и скопируйте туда изображения.");
    return;
}

var mlContext = new MLContext(seed: 42);

IEnumerable<ImageData> images = LoadImagesFromDirectory(trainRoot);
IDataView dataView = mlContext.Data.LoadFromEnumerable(images);

var split = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2, seed: 42);

var pipeline = mlContext.Transforms.Conversion
    .MapValueToKey(outputColumnName: "LabelAsKey", inputColumnName: "Label")
    .Append(mlContext.Transforms.LoadRawImageBytes(
        outputColumnName: "Image",
        imageFolder: null,
        inputColumnName: "ImagePath"))
    .Append(mlContext.MulticlassClassification.Trainers.ImageClassification(
        featureColumnName: "Image",
        labelColumnName: "LabelAsKey",
        arch: ImageClassificationTrainer.Architecture.InceptionV3))
    .Append(mlContext.Transforms.Conversion
        .MapKeyToValue(outputColumnName: "PredictedLabel", inputColumnName: "PredictedLabel"));

Console.WriteLine("Обучение модели (InceptionV3)...");
ITransformer trainedModel = pipeline.Fit(split.TrainSet);

mlContext.Model.Save(trainedModel, split.TrainSet.Schema, modelOutputPath);
Console.WriteLine($"Модель сохранена: {modelOutputPath}");

IDataView predictions = trainedModel.Transform(split.TestSet);
var metrics = mlContext.MulticlassClassification.Evaluate(
    predictions,
    labelColumnName: "LabelAsKey",
    predictedLabelColumnName: "PredictedLabel");

Console.WriteLine($"MicroAccuracy: {metrics.MicroAccuracy:P2}");
Console.WriteLine($"MacroAccuracy: {metrics.MacroAccuracy:P2}");
Console.WriteLine(metrics.ConfusionMatrix.GetFormattedConfusionTable());

string sampleTestImage = Directory
    .EnumerateFiles(Path.Combine(baseDir, "assets", "test"), "*.*", SearchOption.AllDirectories)
    .FirstOrDefault(IsSupportedImage) ?? string.Empty;

if (!string.IsNullOrEmpty(sampleTestImage))
{
    using var service = new ImagePredictionService(modelOutputPath);
    ModelOutput singleResult = await service.PredictAsync(sampleTestImage);
    var top3 = service.GetTopPredictions(singleResult, topK: 3);

    Console.WriteLine($"Тестовый файл: {sampleTestImage}");
    Console.WriteLine($"Предсказанный класс: {singleResult.PredictedLabel}");
    foreach (var item in top3)
    {
        Console.WriteLine($"  - {item.Label}: {item.Confidence:P1}");
    }
}

static IEnumerable<ImageData> LoadImagesFromDirectory(string folder)
{
    foreach (string file in Directory.EnumerateFiles(folder, "*.*", SearchOption.AllDirectories))
    {
        if (!IsSupportedImage(file))
            continue;

        string? parentName = Directory.GetParent(file)?.Name;
        if (string.IsNullOrWhiteSpace(parentName))
            continue;

        yield return new ImageData
        {
            ImagePath = file,
            Label = parentName
        };
    }
}

static bool IsSupportedImage(string path)
{
    string ext = Path.GetExtension(path).ToLowerInvariant();
    return ext is ".jpg" or ".jpeg" or ".png";
}
