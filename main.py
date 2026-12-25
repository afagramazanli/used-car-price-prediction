# Pandas kitabxanasını idxal edirik.
import pandas as pd

# Dataseti oxuyuruq.
df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")

# İlk beş sətri göstəririk.
print(df.head())

# Datasetin ölçüsünü göstəririk.
print(df.shape)

# Sütun adlarını göstəririk.
print(df.columns)

# Sütunların məlumat tiplərini və boş olmayan dəyərləri yoxlayırıq.
df.info()

# Rəqəmsal sütunların statistik göstəricilərini göstəririk.
print(df.describe())


# Boş dəyərlərin sayını sütunlar üzrə göstəririk.
print("\nMissing values per column:")
print(df.isnull().sum())

# Təkrarlanan sətirlərin sayını göstəririk.
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Sütunların məlumat tiplərini göstəririk.
print("\nData types:")
print(df.dtypes)

# Kateqorik sütunların fərqli dəyər sayını və ən çox rast gəlinən 10 dəyəri göstəririk.
categorical_columns = df.select_dtypes(include=["object", "category"]).columns
for column in categorical_columns:
    print(f"\n{column} — fərqli dəyər sayı: {df[column].nunique()}")
    print(df[column].value_counts().head(10))

# Rəqəmsal sütunların minimum və maksimum dəyərlərini göstəririk.
numerical_columns = df.select_dtypes(include="number").columns
print("\nNumerical column ranges:")
print(df[numerical_columns].agg(["min", "max"]))

# Rəqəmsal sütunlardakı mənfi dəyərlərin sayını yoxlayırıq.
print("\nNegative values in numerical columns:")
print((df[numerical_columns] < 0).sum())

# Outlier araşdırması üçün kvartilləri, IQR və sərhədləri hesablayırıq.
print("\nOutlier summary:")
outlier_summary = pd.DataFrame({
    "Q1": df[numerical_columns].quantile(0.25),
    "Q3": df[numerical_columns].quantile(0.75),
})
outlier_summary["IQR"] = outlier_summary["Q3"] - outlier_summary["Q1"]
outlier_summary["Lower Bound"] = outlier_summary["Q1"] - 1.5 * outlier_summary["IQR"]
outlier_summary["Upper Bound"] = outlier_summary["Q3"] + 1.5 * outlier_summary["IQR"]
print(outlier_summary)


# Duplicate sətirlərin ilk 20 nümunəsini göstəririk.
duplicate_rows = df[df.duplicated(keep=False)]
print("\nDuplicate rows — first 20 examples:")
print(duplicate_rows.head(20))

# Duplicate sətirlərin sayını yenidən göstəririk.
print("\nDuplicate row count:")
print(df.duplicated().sum())

# Bütün sütunlar üzrə eyni sətirləri qruplaşdırıb sayırıq.
duplicate_groups = (
    df.groupby(list(df.columns), dropna=False)
    .size()
    .reset_index(name="Təkrar sayı")
)

# Yalnız təkrarlanan qrupları saxlayıb ilk 5-ni göstəririk.
duplicate_groups = duplicate_groups[duplicate_groups["Təkrar sayı"] > 1]
print("\nİlk 5 duplicate qrup:")
print(duplicate_groups.head(5).to_string(index=False))

# Sütunlar üzrə boş dəyərlərin sayını göstəririk.
print("\nMissing values per column:")
print(df.isnull().sum())


# IQR sərhədlərindən kənardakı dəyərlərin sayını sütunlar üzrə hesablayırıq.
outlier_counts = (
    (df[numerical_columns] < outlier_summary["Lower Bound"])
    | (df[numerical_columns] > outlier_summary["Upper Bound"])
).sum()

# Hər rəqəmsal sütunun outlier sayını göstəririk.
print("\nOutlier sayı sütunlar üzrə:")
print(outlier_counts)


# Hər rəqəmsal sütun üzrə IQR sərhədlərindən kənar sətirləri seçirik.
outlier_display_columns = ["name", "year", "selling_price", "km_driven"]
for column in numerical_columns:
    lower_bound = outlier_summary.loc[column, "Lower Bound"]
    upper_bound = outlier_summary.loc[column, "Upper Bound"]
    outlier_mask = (df[column] < lower_bound) | (df[column] > upper_bound)
    outlier_rows = df.loc[outlier_mask, outlier_display_columns]

    # Nəticələri hər rəqəmsal sütun üçün ayrıca və oxunaqlı göstəririk.
    print(f"\n{column} sütunu üzrə outlier sətirləri ({len(outlier_rows)}):")
    if outlier_rows.empty:
        print("Outlier tapılmadı.")
    else:
        print(outlier_rows.to_string(index=False))


# Bütün sütunları eyni olan sətirləri qruplaşdırıb sayırıq.
exact_duplicate_groups = (
    df.groupby(list(df.columns), dropna=False)
    .size()
    .reset_index(name="Təkrar sayı")
)
exact_duplicate_groups = exact_duplicate_groups[
    exact_duplicate_groups["Təkrar sayı"] > 1
]

# Exact duplicate sətirlərin və qrupların sayını göstəririk.
exact_duplicate_count = df.duplicated().sum()
print("\nExact duplicate sətirlərin sayı:", exact_duplicate_count)
print("Təkrarlanan qrupların sayı:", len(exact_duplicate_groups))

# Hər duplicate qrupun məlumatlarını və təkrar sayını göstəririk.
print("\nExact duplicate qruplar və təkrar sayı:")
if exact_duplicate_groups.empty:
    print("Təkrarlanan qrup tapılmadı.")
else:
    print(exact_duplicate_groups.to_string(index=False))


# Orijinal datasetin surətini yaradırıq.
df_copy = df.copy()

# Tam eyni sətirləri surətdən silib nəticəni saxlayırıq.
df_clean = df_copy.drop_duplicates()

# Təmizləmədən əvvəlki və sonrakı sətir saylarını göstəririk.
print("\nTəmizləmədən əvvəlki sətir sayı:", len(df_copy))
print("Təmizləmədən sonrakı sətir sayı:", len(df_clean))

# Silinmiş sətirlərin sayını hesablayıb göstəririk.
removed_rows = len(df_copy) - len(df_clean)
print("Silinmiş sətirlərin sayı:", removed_rows)


# Təmizlənmiş datasetdə rəqəmsal sütunları müəyyən edirik.
clean_numerical_columns = df_clean.select_dtypes(include="number").columns

# Hər rəqəmsal sütun üçün Q1, Q3 və IQR hesablayırıq.
clean_outlier_summary = pd.DataFrame({
    "Q1": df_clean[clean_numerical_columns].quantile(0.25),
    "Q3": df_clean[clean_numerical_columns].quantile(0.75),
})
clean_outlier_summary["IQR"] = (
    clean_outlier_summary["Q3"] - clean_outlier_summary["Q1"]
)

# IQR əsasında aşağı və yuxarı sərhədləri hesablayırıq.
clean_outlier_summary["Lower Bound"] = (
    clean_outlier_summary["Q1"] - 1.5 * clean_outlier_summary["IQR"]
)
clean_outlier_summary["Upper Bound"] = (
    clean_outlier_summary["Q3"] + 1.5 * clean_outlier_summary["IQR"]
)

# Sərhədlərdən kənardakı dəyərlərin sayını sütunlar üzrə hesablayırıq.
clean_outlier_counts = (
    (
        df_clean[clean_numerical_columns]
        .lt(clean_outlier_summary["Lower Bound"])
        | df_clean[clean_numerical_columns]
        .gt(clean_outlier_summary["Upper Bound"])
    ).sum()
)

# Təmizlənmiş dataset üzrə sərhədləri və outlier saylarını göstəririk.
clean_outlier_summary["Outlier sayı"] = clean_outlier_counts
print("\ndf_clean üzrə IQR outlier analizi:")
print(clean_outlier_summary.to_string())


# Hər rəqəmsal sütun üzrə outlier sətirləri seçirik.
clean_outlier_display_columns = ["name", "year", "selling_price", "km_driven"]
for column in clean_numerical_columns:
    lower_bound = clean_outlier_summary.loc[column, "Lower Bound"]
    upper_bound = clean_outlier_summary.loc[column, "Upper Bound"]
    outlier_mask = (df_clean[column] < lower_bound) | (df_clean[column] > upper_bound)
    outlier_examples = df_clean.loc[outlier_mask, clean_outlier_display_columns]

    # Hər sütun üzrə ilk 20 nümunəni oxunaqlı formada göstəririk.
    print(f"\n{column} sütunu üzrə ilk 20 outlier nümunəsi:")
    if outlier_examples.empty:
        print("Outlier tapılmadı.")
    else:
        print(outlier_examples.head(20).to_string(index=False))


# df_clean rəqəmsal sütunlarında mənfi dəyərlərin sayını göstəririk.
print("\ndf_clean — rəqəmsal sütunlarda mənfi dəyərlər:")
print(df_clean[clean_numerical_columns].lt(0).sum())

# Əsas rəqəmsal sütunlarda sıfır və mənfi dəyərlərin sayını göstəririk.
validation_columns = ["year", "selling_price", "km_driven"]
print("\ndf_clean — sütunlar üzrə sıfır və mənfi dəyərlər:")
for column in validation_columns:
    non_positive_count = df_clean[column].le(0).sum()
    print(f"{column}: {non_positive_count}")

# Sıfır və ya mənfi rəqəmsal dəyəri olan şübhəli sətirləri seçirik.
suspicious_mask = df_clean[validation_columns].le(0).any(axis=1)
suspicious_columns = ["name", *clean_numerical_columns]
suspicious_rows = df_clean.loc[suspicious_mask, suspicious_columns]

# Şübhəli sətirləri avtomobilin adı və rəqəmsal dəyərlərlə göstəririk.
print("\ndf_clean — şübhəli sətirlər:")
if suspicious_rows.empty:
    print("Şübhəli sətir tapılmadı.")
else:
    print(suspicious_rows.to_string(index=False))


# df_clean datasetində ilk 30 avtomobil adını göstəririk.
print("\ndf_clean — ilk 30 avtomobil adı:")
print(df_clean["name"].head(30).to_string(index=False))

# name sütunundakı fərqli dəyərlərin sayını göstəririk.
print("\nFərqli avtomobil adlarının sayı:", df_clean["name"].nunique())

# Ən çox təkrarlanan 20 avtomobil adını və sayını göstəririk.
print("\nƏn çox təkrarlanan 20 avtomobil adı:")
print(df_clean["name"].value_counts().head(20).to_string())


# Datasetdə rast gəlinən markaları nümunələri ilə müəyyən edirik.
brand_patterns = [
    ("Land Rover", r"^Land Rover(?:\s|$)"),
    ("Mahindra Renault", r"^Mahindra Renault(?:\s|$)"),
    ("Mercedes-Benz", r"^Mercedes-Benz(?:\s|$)"),
    ("Ambassador", r"^Ambassador(?:\s|$)"),
    ("Audi", r"^Audi(?:\s|$)"),
    ("BMW", r"^BMW(?:\s|$)"),
    ("Chevrolet", r"^Chevrolet(?:\s|$)"),
    ("Daewoo", r"^Daewoo(?:\s|$)"),
    ("Datsun", r"^Datsun(?:\s|$)"),
    ("Fiat", r"^Fiat(?:\s|$)"),
    ("Force", r"^Force(?:\s|$)"),
    ("Ford", r"^Ford(?:\s|$)"),
    ("Honda", r"^Honda(?:\s|$)"),
    ("Hyundai", r"^Hyundai(?:\s|$)"),
    ("Isuzu", r"^Isuzu(?:\s|$)"),
    ("Jaguar", r"^Jaguar(?:\s|$)"),
    ("Jeep", r"^Jeep(?:\s|$)"),
    ("Kia", r"^Kia(?:\s|$)"),
    ("MG", r"^MG(?:\s|$)"),
    ("Mahindra", r"^Mahindra(?:\s|$)"),
    ("Maruti", r"^Maruti(?:\s|$)"),
    ("Mitsubishi", r"^Mitsubishi(?:\s|$)"),
    ("Nissan", r"^Nissan(?:\s|$)"),
    ("Opel", r"^Opel(?:Corsa)?(?:\s|$)"),
    ("Renault", r"^Renault(?:\s|$)"),
    ("Skoda", r"^Skoda(?:\s|$)"),
    ("Tata", r"^Tata(?:\s|$)"),
    ("Toyota", r"^Toyota(?:\s|$)"),
    ("Volkswagen", r"^Volkswagen(?:\s|$)"),
    ("Volvo", r"^Volvo(?:\s|$)"),
]

# Avtomobil adlarını daha spesifik marka nümunələri ilə uyğunlaşdırıb sayırıq.
car_names = df_clean["name"]
unassigned_names = pd.Series(True, index=df_clean.index)
brand_counts = {}
for brand, pattern in brand_patterns:
    matched_names = unassigned_names & car_names.str.match(pattern, na=False)
    brand_counts[brand] = matched_names.sum()
    unassigned_names.loc[matched_names] = False

# Markaları rast gəlinmə sayına görə azalan sıra ilə göstəririk.
brand_counts = pd.Series(brand_counts)
brand_counts = brand_counts[brand_counts > 0].sort_values(ascending=False)
print("\ndf_clean — avtomobil markalarının rast gəlinmə sayı:")
print(brand_counts.to_string())


# Heç bir marka nümunəsinə uyğun gəlməyən sətirləri seçirik.
unmatched_brand_rows = df_clean.loc[unassigned_names]

# Uyğun gəlməyən sətirlərin tam siyahısını və sayını göstəririk.
print("\nHeç bir markaya uyğun gəlməyən sətirlər:")
if unmatched_brand_rows.empty:
    print("Uyğun gəlməyən sətir yoxdur.")
else:
    print(unmatched_brand_rows.to_string(index=False))
print("\nUyğun gəlməyən sətirlərin sayı:", len(unmatched_brand_rows))

# Bütün marka saylarının cəmini datasetin ümumi sətir sayı ilə müqayisə edirik.
matched_brand_row_count = int(brand_counts.sum())
print("df_clean sətirlərinin ümumi sayı:", len(df_clean))
print("Bütün markalar üzrə hesablanan sətirlərin sayı:", matched_brand_row_count)
print("Say fərqi:", len(df_clean) - matched_brand_row_count)


# Hər sətirin marka nəticəsini əvvəlcə boş dəyərlə hazırlayırıq.
brand_values = pd.Series(pd.NA, index=df_clean.index, dtype="object")  # Sətir indekslərini qoruyuruq.
# Hələ markası təyin edilməmiş sətirləri işarələyirik.
brand_assignment_mask = pd.Series(True, index=df_clean.index)  # Bütün sətirlər başlanğıcda namizəddir.
# Mövcud marka nümunələrini ardıcıllıqla tətbiq edirik.
for brand, pattern in brand_patterns:  # Hər marka üçün regex nümunəsini götürürük.
    matched_rows = brand_assignment_mask & df_clean["name"].str.match(pattern, na=False)  # Uyğun adları tapırıq.
    brand_values.loc[matched_rows] = brand  # Uyğun sətirlərə marka adını yazırıq.
    brand_assignment_mask.loc[matched_rows] = False  # Sətirin yenidən başqa markaya düşməsinin qarşısını alırıq.
# Marka nəticələrini df_clean-ə yeni sütun kimi əlavə edirik.
df_clean["brand"] = brand_values  # Mövcud məlumat və sətirlər saxlanılır.
# Yeni brand sütununun ilk 20 dəyərini göstəririk.
print("\ndf_clean — brand sütununun ilk 20 sətri:")  # Nəticə üçün başlıq çap edirik.
print(df_clean["brand"].head(20).to_string(index=False))  # İlk 20 markanı tam göstəririk.
# Markaların sayını, varsa təyin edilməmiş dəyərlərlə birlikdə göstəririk.
print("\ndf_clean — brand üzrə sətir sayı:")  # Saylar üçün başlıq çap edirik.
print(df_clean["brand"].value_counts(dropna=False).to_string())  # Hər markanın sayını çap edirik.


# Brand sütunundakı boş dəyərlərin sayını göstəririk.
print("\nBrand sütununda NaN sayı:", df_clean["brand"].isna().sum())
# df_clean datasetindəki ümumi sətir sayını göstəririk.
print("İndiki df_clean sətir sayı:", len(df_clean))
# NaN olmayan unikal marka sayını göstəririk.
print("Unikal marka sayı:", df_clean["brand"].nunique())
# Brand əlavə edilməzdən əvvəlki sətir sayını təmizlənmiş surətdən hesablayırıq.
previous_df_clean_row_count = len(df_copy.drop_duplicates())
# Əvvəlki və indiki sətir saylarını müqayisə edirik.
print("Əvvəlki df_clean sətir sayı:", previous_df_clean_row_count)
print("Sətir sayı dəyişməyib:", previous_df_clean_row_count == len(df_clean))


from sklearn.compose import ColumnTransformer  # Sütunlara görə preprocessing qurmaq üçün idxal edirik.
from sklearn.preprocessing import OneHotEncoder  # Kateqorik dəyərləri kodlaşdırmaq üçün idxal edirik.

feature_columns = ["year", "km_driven", "brand", "fuel", "seller_type", "transmission", "owner"]  # Model input sütunlarını seçirik.
X = df_clean[feature_columns]  # Input feature-ləri X-də saxlayırıq.
y = df_clean["selling_price"]  # Target dəyişənini y-də saxlayırıq.

numerical_features = ["year", "km_driven"]  # Numerical sütunları müəyyən edirik.
categorical_features = ["brand", "fuel", "seller_type", "transmission", "owner"]  # Categorical sütunları müəyyən edirik.

preprocessor = ColumnTransformer(  # Kateqorik və numerical sütunlar üçün preprocessing qururuq.
    transformers=[  # Hər sütun qrupuna tətbiq olunacaq qaydaları təyin edirik.
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),  # Kateqorik sütunları OneHotEncoder ilə hazırlayırıq.
        ("numerical", "passthrough", numerical_features),  # Numerical sütunları olduğu kimi saxlayırıq.
    ]  # Preprocessing qaydalarının siyahısını bitiririk.
)  # Preprocessor obyektini yaradırıq, fit və transform etmirik.

print("\nX ölçüsü:", X.shape)  # Input feature-lərin ölçüsünü göstəririk.
print("y ölçüsü:", y.shape)  # Target dəyişəninin ölçüsünü göstəririk.
print("Numerical sütunlar:", numerical_features)  # Numerical sütunların adlarını göstəririk.
print("Categorical sütunlar:", categorical_features)  # Categorical sütunların adlarını göstəririk.


# 6-cı mərhələ: məlumatı training və testing hissələrinə bölürük.
from sklearn.model_selection import train_test_split  # Train-test bölünməsi funksiyasını idxal edirik.

X_train, X_test, y_train, y_test = train_test_split(  # Feature və target məlumatlarını ayırırıq.
    X,  # Input feature-ləri bölünmə funksiyasına veririk.
    y,  # Target dəyişənini bölünmə funksiyasına veririk.
    test_size=0.2,  # Məlumatın 20 faizini testing üçün saxlayırıq.
    random_state=42,  # Təkrar icrada eyni bölünməni təmin edirik.
)  # Bölünmüş hissələri dəyişənlərdə saxlayırıq.

print("\nX_train ölçüsü:", X_train.shape)  # Training feature-lərinin ölçüsünü göstəririk.
print("X_test ölçüsü:", X_test.shape)  # Testing feature-lərinin ölçüsünü göstəririk.
print("y_train ölçüsü:", y_train.shape)  # Training target ölçüsünü göstəririk.
print("y_test ölçüsü:", y_test.shape)  # Testing target ölçüsünü göstəririk.


# Modellər üçün lazım olan kitabxanaları idxal edirik.
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Müqayisə üçün modelləri hazırlayırıq.
models = {
    "DummyRegressor": DummyRegressor(strategy="mean"),
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
    ),
}

# Hər model üçün ayrıca pipeline yaradıb yalnız training məlumatında öyrədirik.
trained_pipelines = {}
predictions = {}

for model_name, model in models.items():
    pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("model", model),
    ])
    pipeline.fit(X_train, y_train)
    predictions[model_name] = pipeline.predict(X_test)
    trained_pipelines[model_name] = pipeline

    # Təlimin tamamlandığını və test proqnozlarının yarandığını yoxlayırıq.
    print(
        f"{model_name}: təlim tamamlandı; "
        f"{len(predictions[model_name])} proqnoz yaradıldı."
    )


# Qiymətləndirmə metriklərini idxal edirik.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Hər modelin hazır proqnozları üzrə metrikləri hesablayırıq.
evaluation_results = {}
for model_name, y_pred in predictions.items():
    evaluation_results[model_name] = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": mean_squared_error(y_test, y_pred) ** 0.5,
        "R²": r2_score(y_test, y_pred),
    }

# Nəticələri cədvələ çevirib MAE-yə görə artan sıra ilə göstəririk.
evaluation_df = pd.DataFrame.from_dict(evaluation_results, orient="index")
evaluation_df = evaluation_df.sort_values("MAE")
print("\nModel qiymətləndirmə nəticələri (MAE-yə görə artan sıra):")
print(evaluation_df.to_string())


# Cross-validation üçün funksiyaları idxal edirik.
from sklearn.model_selection import cross_val_score, KFold

# Təkrarlana bilən, qarışdırılmış 5 fold bölgüsü yaradırıq.
cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)

# Hər model üçün 5-fold cross-validation nəticələrini saxlayırıq.
cv_results = {}
for model_name, pipeline in trained_pipelines.items():
    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv_strategy,
        scoring="neg_mean_absolute_error",
    )

    # Mənfi MAE nəticələrini müsbət qiymətə çeviririk.
    mae_scores = -scores

    cv_results[model_name] = {
        "Mean MAE": mae_scores.mean(),
        "Std MAE": mae_scores.std(),
    }

# Nəticələri DataFrame şəklində göstəririk.
cv_df = pd.DataFrame.from_dict(cv_results, orient="index")
cv_df = cv_df.sort_values("Mean MAE")

print("\n5-Fold Cross-Validation nəticələri:")
print(cv_df.to_string())


# Artıq fit edilmiş RandomForestRegressor Pipeline-ını yekun model kimi götürürük.
final_model_name = "RandomForestRegressor"
final_model = trained_pipelines[final_model_name]

# Mövcud test qiymətləndirmə nəticələrini götürürük.
final_metrics = evaluation_df.loc[final_model_name, ["MAE", "RMSE", "R²"]]

# Pipeline daxilindəki fit edilmiş RandomForestRegressor obyektini əldə edirik.
final_estimator = final_model.named_steps["model"]

# Yekun modelin adını və əvvəl hesablanmış test metriklərini göstəririk.
print("\nYekun model:", final_model_name)
print("Test nəticələri:")
print(final_metrics.to_string())

# Modelin istifadə etdiyi parametrləri göstəririk.
print("\nRandomForestRegressor parametrləri:")
print(final_estimator.get_params())
