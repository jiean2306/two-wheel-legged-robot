# Keep JNI native bridge methods intact.
-keepclasseswithmembernames class * {
    native <methods>;
}
-keep class com.robotvision.honor8x.YoloNcnnDetector { *; }
