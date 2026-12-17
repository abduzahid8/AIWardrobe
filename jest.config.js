module.exports = {
  preset: 'jest-expo',
  setupFiles: ['./jest.setup.js'],
  transformIgnorePatterns: [
    'node_modules/(?!((jest-)?react-native|@react-native(-community)?)|expo(nent)?|@expo(nent)?/.*|@expo-google-fonts/.*|react-navigation|@react-navigation/.*|@unimodules/.*|unimodules|sentry-expo|native-base|react-native-svg)',
  ],
  testRegex: '__tests__/.*\\.(test|spec)\\.[jt]sx?$',
  moduleNameMapper: {
    '^react-native/react-private-interface$':
      '<rootDir>/node_modules/react-native/src/react-private-interface.js',
    '^react-native/setup-env$':
      '<rootDir>/node_modules/react-native/src/setup-env.js',
    '^react-native/asset-registry$':
      '<rootDir>/node_modules/react-native/src/asset-registry.js',
    '^react-native/unstable-internals-do-not-use$':
      '<rootDir>/node_modules/react-native/src/unstable-internals-do-not-use.js',
    '^@/(.*)$': '<rootDir>/src/$1',
  },
  collectCoverageFrom: [
    'store/**/*.ts',
    'src/services/**/*.ts',
    'src/config/**/*.ts',
    'navigation/**/*.tsx',
    '!**/*.d.ts',
  ],
};
